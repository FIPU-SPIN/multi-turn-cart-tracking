"""Products with their allowed units and attribute values, and quantity ranges."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from sim.schema import normalize_text

COUNT_UNITS = ("bottle", "can", "jar", "carton")
MEASURE_UNITS = ("g", "ml", "kg", "l")
SIZES = ("small", "medium", "large", "family size")

_LISTS = ("units", "brands", "sizes", "variants")


@dataclass(frozen=True)
class Product:
    name: str
    units: tuple[str, ...]
    brands: tuple[str, ...]
    sizes: tuple[str, ...]
    variants: tuple[str, ...]


def quantities(unit: str | None) -> range:
    if unit in ("g", "ml"):
        return range(100, 1001, 50)
    if unit in ("kg", "l"):
        return range(1, 6)
    return range(1, 31)


def options(product: Product, field: str) -> tuple[str, ...]:
    """Allowed values of the attribute "brand", "size" or "variant"."""
    return {"brand": product.brands, "size": product.sizes, "variant": product.variants}[field]


def load_catalog(path: str | Path) -> tuple[Product, ...]:
    products: dict[str, Product] = {}
    for entry in json.loads(Path(path).read_text(encoding="utf-8")):
        product = _product(entry)
        if product.name in products:
            raise ValueError(f"{product.name}: listed twice")
        products[product.name] = product
    return tuple(products.values())


def _product(entry: dict) -> Product:
    name = normalize_text(entry.get("name", ""))
    if set(entry) != {"name", *_LISTS}:
        raise ValueError(f"{name}: must have exactly the keys name, {', '.join(_LISTS)}")
    if not name:
        raise ValueError(f"a product has no name: {entry}")
    lists = {key: tuple(normalize_text(value) for value in entry[key]) for key in _LISTS}
    for key, values in lists.items():
        if len(set(values)) != len(values):
            raise ValueError(f"{name}: repeated value in {key}")
    for key, allowed in (("units", COUNT_UNITS + MEASURE_UNITS), ("sizes", SIZES)):
        unknown = [value for value in lists[key] if value not in allowed]
        if unknown:
            raise ValueError(f"{name}: unknown {key} {', '.join(unknown)}")
    if max(len(lists[key]) for key in ("brands", "sizes", "variants")) < 2:
        raise ValueError(f"{name}: needs at least two brands, sizes or variants")
    return Product(name, **lists)
