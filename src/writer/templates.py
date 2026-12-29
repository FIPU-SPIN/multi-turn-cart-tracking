"""One plain sentence per plan: the fallback when the writer model never passes the rules."""
from __future__ import annotations

from sim.catalog import MEASURE_UNITS
from sim.schema import Line
from writer.plan import Part, Plan

ORDINALS = "first second third fourth fifth sixth seventh eighth ninth tenth".split()


def sentence(plan: Plan) -> str:
    steps = [_step(part) for part in plan.parts]
    if plan.where == "same":
        return f"Please {_step(plan.wrong)}. No, sorry, I meant: {steps[-1]}."
    if plan.where == "across":
        return f"Sorry, that was a mistake. I meant: please {steps[-1]}."
    return f"Please {', and '.join(steps)}."


def item(part: Part) -> str:
    """The quantity and what it is: "3 jars of alba honey", "2 of those", "500 g of it"."""
    what = part.name and described(part)
    quantity = part.quantity
    if part.unit:
        unit = part.unit
        if unit not in MEASURE_UNITS and part.number != 1:
            unit += "s"
        quantity = f"{quantity.removesuffix(' of')} {unit}" if part.number != 2 else f"{quantity} {unit}"
        return f"{quantity} of {what or _pointer(part)}"
    if what:
        return f"{quantity} {what}"
    return f"{quantity.removesuffix(' of')} of {_pointer(part)}"


def described(part: Part) -> str:
    return " ".join([*(value for _, value in part.attributes), part.name])


def describe_line(line: Line) -> str:
    values = [v for v in vars(line.attributes).values() if v is not None]
    return " ".join([*values, line.product])


def _pointer(part: Part) -> str:
    if part.ref.kind == "ordinal":
        return f"the {ORDINALS[part.ref.position - 1]} item"
    return "it"


def _what(part: Part) -> str:
    return f"the {described(part)}" if part.name else _pointer(part)


def _step(part: Part) -> str:
    if part.ref.kind == "same_but":
        return _same_but(part)
    if part.effect == "undone":
        return "undo that last change"
    if part.effect == "cleared":
        return "empty the whole cart"
    if part.op.action == "add":
        return f"add {item(part)}" + (" on top of what I have" if part.before else "")
    if part.op.action == "remove":
        if part.quantity is None:
            return f"remove {_what(part)} from my cart"
        return f"remove {item(part)} from my cart"
    if part.changes:
        ((_, value),) = part.attributes
        what = f"the {part.name}" if part.name else _pointer(part)
        return f"change {what} to {value}"
    unit = f" {part.unit}" if part.unit else ""
    return f"change {_what(part)} to {part.quantity}{unit}"


def _same_but(part: Part) -> str:
    base = part.ref.base
    if part.changes == "product":
        source = f" as the {describe_line(base)}" if part.base_named else ""
        return f"also add the same amount of {part.name}{source}"
    ((_, value),) = part.attributes
    source = f" as the {describe_line(base)}" if part.base_named else " again"
    return f"also add the same{source}, but {value}"
