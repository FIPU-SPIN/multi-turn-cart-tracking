"""Cart lines and operations, and their JSON form at each schema level."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

LEVELS = ("L1", "L2", "L3")
ACTIONS = ("add", "remove", "update", "undo", "clear")
ATTRIBUTE_FIELDS = ("brand", "size", "variant")


class SchemaError(ValueError):
    """The JSON does not have exactly the shape its schema level requires."""


@dataclass(frozen=True)
class Attributes:
    brand: str | None = None
    size: str | None = None
    variant: str | None = None


@dataclass(frozen=True)
class Line:
    product: str
    quantity: int
    unit: str | None = None
    attributes: Attributes = Attributes()


@dataclass(frozen=True)
class Op:
    action: str
    product: str | None = None
    quantity: int | None = None
    unit: str | None = None
    attributes: Attributes = Attributes()


Cart = tuple[Line, ...]


def normalize_text(value: str) -> str:
    """Same rule as the noisy-parsing paper: only case and whitespace."""
    return " ".join(value.split()).casefold()


def _item_keys(level: str) -> tuple[str, ...]:
    if level not in LEVELS:
        raise ValueError(f"unknown schema level: {level!r}")
    return ("product", "quantity", "unit", "attributes")[: 2 + LEVELS.index(level)]


def _item_to_json(item: Line | Op, level: str) -> dict:
    data = {}
    for key in _item_keys(level):
        value = getattr(item, key)
        if key == "attributes":
            value = {field: getattr(value, field) for field in ATTRIBUTE_FIELDS}
        data[key] = value
    return data


def cart_to_json(cart: Cart, level: str) -> dict:
    return {"cart": [_item_to_json(line, level) for line in cart]}


def ops_to_json(ops: Sequence[Op], level: str) -> dict:
    return {"operations": [{"action": op.action, **_item_to_json(op, level)} for op in ops]}


def _check_keys(obj: object, keys: Sequence[str], what: str) -> dict:
    if not isinstance(obj, dict):
        raise SchemaError(f"{what} must be an object")
    if set(obj) != set(keys):
        raise SchemaError(f"{what} must have exactly the keys {', '.join(keys)}")
    return obj


def _text(value: object, key: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise SchemaError(f"{key} must be text or null")
    return normalize_text(value)


def _item_fields(obj: dict, level: str) -> dict:
    fields = {"product": _text(obj["product"], "product")}
    quantity = obj["quantity"]
    if quantity is not None and type(quantity) is not int:
        raise SchemaError("quantity must be a whole number or null")
    fields["quantity"] = quantity
    if "unit" in _item_keys(level):
        fields["unit"] = _text(obj["unit"], "unit")
    if "attributes" in _item_keys(level):
        values = _check_keys(obj["attributes"], ATTRIBUTE_FIELDS, "attributes")
        fields["attributes"] = Attributes(**{k: _text(values[k], k) for k in ATTRIBUTE_FIELDS})
    return fields


def _items(obj: object, key: str) -> list:
    items = _check_keys(obj, (key,), "the answer")[key]
    if not isinstance(items, list):
        raise SchemaError(f"{key} must be a list")
    return items


def cart_from_json(obj: object, level: str) -> Cart:
    lines = []
    for item in _items(obj, "cart"):
        fields = _item_fields(_check_keys(item, _item_keys(level), "a cart line"), level)
        if not fields["product"]:
            raise SchemaError("a cart line needs a product")
        if fields["quantity"] is None:
            raise SchemaError("a cart line needs a quantity")
        lines.append(Line(**fields))
    return tuple(lines)


def ops_from_json(obj: object, level: str) -> tuple[Op, ...]:
    ops = []
    for item in _items(obj, "operations"):
        _check_keys(item, ("action", *_item_keys(level)), "an operation")
        action = _text(item["action"], "action")
        if action not in ACTIONS:
            raise SchemaError(f"action must be one of {', '.join(ACTIONS)}")
        ops.append(Op(action, **_item_fields(item, level)))
    return tuple(ops)
