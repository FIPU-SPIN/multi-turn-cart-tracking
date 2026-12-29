import pytest

from sim.catalog import Product

UNIT_CYCLE = (("bottle", "can"), ("g", "kg"), ("ml", "l"), ())


def _make_catalog(prefix: str, n: int = 60) -> tuple[Product, ...]:
    return tuple(
        Product(
            name=f"{prefix} {i:02d}",
            units=UNIT_CYCLE[i % 4],
            brands=("alba", "borealis"),
            sizes=("small", "large"),
            variants=("plain", "spicy", "sweet"),
        )
        for i in range(1, n + 1)
    )


@pytest.fixture(scope="session")
def make_catalog():
    return _make_catalog
