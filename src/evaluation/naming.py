"""Splits wrong carts into naming slips and other mistakes: python3 -m evaluation.naming DATA FOLDER [FOLDER ...]

An extra count next to the main score, which stays strict. Added after the first test results of the trained
models were seen, so it is a description of the errors and not a planned measure.
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from evaluation.prompts import SETUPS
from evaluation.report import table
from evaluation.run import MODELS
from evaluation.score import same_words
from sim.cart import same_cart
from sim.conversation import conversation_from_dict
from sim.schema import Cart, Line, cart_from_json
from writer.work import load_rows

KINDS = ("correct", "split differently", "written differently", "shortened", "wrong brand", "other mistake")


def _words(name: str | None) -> list[str]:
    return (name or "").lower().replace("-", " ").split()


def _joined(name: str) -> str:
    """Without spaces, hyphens and plural endings: "e reader" and "e-reader" are the same."""
    return "".join(word.removesuffix("s") for word in _words(name))


def _all_words(line: Line) -> list[str]:
    """The words of product and variant in any order, without hyphens and plural endings."""
    return sorted(word.removesuffix("s") for word in _words(line.product) + _words(line.attributes.variant))


def slip(gold: Line, line: Line) -> int | None:
    """0: the same line, 1: the name is written or split differently, 2: words at its start are missing,
    3: another brand name (with any slip in the name), None: another line."""
    a, b = gold.attributes, line.attributes
    if a.brand and b.brand and _words(a.brand) != _words(b.brand):
        return None if slip(gold, replace(line, attributes=replace(b, brand=a.brand))) is None else 3
    if (gold.quantity, gold.unit, _words(a.brand), _words(a.size)) != (line.quantity, line.unit, _words(b.brand), _words(b.size)):
        return None
    if _words(a.variant) == _words(b.variant) and _joined(gold.product) == _joined(line.product):
        return int(" ".join(gold.product.lower().split()) != " ".join(line.product.lower().split()))
    if _all_words(gold) == _all_words(line):
        return 1
    full, short = _words(gold.product), _words(line.product)
    lost = full[: len(full) - len(short)]
    if short and lost and _joined(" ".join(full[len(lost) :])) == _joined(line.product):
        # the missing words may have moved to the variant
        if _words(b.variant) in (_words(a.variant), _words(a.variant) + lost, lost + _words(a.variant)):
            return 2
    return None


def kind(gold: Cart, cart: Cart, valid: bool) -> str:
    """The worst slip of the cart, or another mistake. "split differently" are exactly the carts that only the
    lenient score accepts: nothing else is wrong in them."""
    if valid and same_cart(cart, gold):
        return KINDS[0]
    if valid and same_words(cart, gold):
        return KINDS[1]
    if not valid or len(gold) != len(cart):
        return KINDS[-1]
    left, worst = list(cart), 0
    for want in gold:
        found = [(s, n) for n, line in enumerate(left) if (s := slip(want, line)) is not None]
        if not found:
            return KINDS[-1]
        s, n = min(found)
        worst = max(worst, s)
        left.pop(n)
    return KINDS[max(worst, 1) + 1]


def count(rows: Sequence[dict], results: Sequence[dict]) -> dict[str, Counter]:
    """Messages by part of the benchmark and kind."""
    by_id = {row["conversation"]["id"]: row for row in rows}
    out: dict[str, Counter] = defaultdict(Counter)
    for result in results:
        conv = conversation_from_dict(by_id[result["id"]]["conversation"])
        part = "main grid" if conv.id.startswith("core-") else conv.id.split("-")[0]
        for turn, got in zip(conv.turns, result["turns"], strict=True):
            out[part][kind(turn.cart, cart_from_json(got["cart"], conv.spec.level), got["valid"])] += 1
    return out


def _job(job: tuple[Path, Path]) -> dict[str, Counter]:
    return count(load_rows(job[0]), load_rows(job[1]))


def main() -> None:
    data, folders = Path(sys.argv[1]), [Path(a) for a in sys.argv[2:]]
    keys = [(f, m, s) for m in MODELS for s in SETUPS for f in folders if (f / f"{m}-{s}-free.jsonl").exists()]
    with ProcessPoolExecutor(12) as pool:
        found = dict(zip(keys, pool.map(_job, [(data, f / f"{m}-{s}-free.jsonl") for f, m, s in keys]), strict=True))
    for part in ("main grid", "noise1"):
        print(f"\n### {part}: own answers, share of messages\n")
        lines = []
        for (folder, m, s), counts in found.items():
            c = counts[part]
            lines.append([m, s, folder.name, *(f"{100 * c[k] / sum(c.values()):.1f}%" for k in KINDS)])
        print(table(["model", "setup", "results", *KINDS], lines))


if __name__ == "__main__":
    main()
