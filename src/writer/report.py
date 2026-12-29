"""What came out of the writing: python3 -m writer.report FILE [--sample N] [--compare FILE]"""
from __future__ import annotations

import argparse
import random
import re
from collections import Counter
from pathlib import Path

from sim.catalog import Product, load_catalog
from sim.cells import _describe_steps
from sim.conversation import conversation_from_dict
from writer import work
from writer.numbers import find_numbers
from writer.plan import plan_conversation
from writer.prompts import ROOT
from writer.rules import check, tidy


def pattern(text: str, products: list[Product]) -> str:
    """The sentence with every product, value and number replaced, to compare phrasing."""
    text = tidy(text)
    for found in reversed(find_numbers(text)):
        text = f"{text[:found.start]}N{text[found.end:]}"
    values = {p.name: "P" for p in products}
    values.update({v: "V" for p in products for v in (*p.brands, *p.sizes, *p.variants)})
    hits = sorted((v for v in values if v in text), key=len, reverse=True)
    for value in hits:
        text = re.sub(rf"(?<![\w-]){re.escape(value)}(?![\w-])", values[value], text)
    return re.sub(r"[^\w' ]", "", text)


def main() -> None:
    parser = argparse.ArgumentParser(prog="writer.report")
    parser.add_argument("file", type=Path)
    parser.add_argument("--seed", type=int, required=True, help="the seed of the writing run")
    parser.add_argument("--sample", type=int, default=0, help="print this many random messages")
    parser.add_argument("--compare", type=Path, help="measure pattern overlap with this file")
    args = parser.parse_args()
    rows = work.load_rows(args.file)
    products = [p for n in ("train", "heldout") for p in load_catalog(ROOT / f"data/catalog/{n}.json")]
    by_name = {p.name: p for p in load_catalog(ROOT / "data/catalog/train.json")}

    totals, by_kind, broken, turns, forms = Counter(), {}, [], [], Counter()
    for row in rows:
        conv = conversation_from_dict(row["conversation"])
        for t, (turn, plan) in enumerate(zip(conv.turns, plan_conversation(conv, args.seed))):
            message = row["messages"][t]
            kind = f"{turn.correction.target} correction" if turn.correction else "+".join(
                dict.fromkeys(ref.kind for ref in turn.refs)
            )
            totals[work.status(message)] += 1
            by_kind.setdefault(kind, Counter())[work.status(message)] += 1
            forms.update(p.quantity for p in plan.parts if p.quantity)
            if message["text"] is not None and conv.noise_tier != 1:
                broken += [(conv.id, t + 1, p) for p in check(plan, message["text"], by_name)]
            turns.append((conv.id, t + 1, _describe_steps(turn), message))
    total = totals.total()
    print(f"{len(rows)} conversations, {total} messages:", dict(totals))
    for kind, counts in sorted(by_kind.items()):
        print(f"  {kind:22}", dict(counts))
    print("rounds:", dict(Counter(m["rounds"] for *_, m in turns)), "| drafts:", dict(Counter(m["drafts"] for *_, m in turns)))
    special = sum(forms[w] for w in ("a couple of", "half a dozen", "a dozen", "two dozen"))
    print(f"dozen words: {special / max(1, forms.total()):.1%} of {forms.total()} quantities")
    print(f"messages that break a rule now: {len(broken)}", broken[:5])
    patterns = [pattern(m["text"], products) for *_, m in turns if m["text"]]
    print(f"different sentence patterns: {len(set(patterns)) / max(1, len(patterns)):.0%} of messages")
    if args.compare:
        others = {pattern(m["text"], products) for r in work.load_rows(args.compare) for m in r["messages"]}
        print(f"patterns also in {args.compare}: {sum(p in others for p in patterns) / len(patterns):.1%}")
    for conv_id, t, steps, message in random.Random(0).sample(turns, min(args.sample, total)):
        print(f"[{conv_id} turn {t}, {work.status(message)}] {steps}\n    {message['text']}")


if __name__ == "__main__":
    main()
