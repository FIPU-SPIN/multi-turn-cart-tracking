"""The strict and the lenient score side by side: python3 -m evaluation.two_scores STRICT LENIENT > FILE

STRICT and LENIENT are folders of evaluation.analysis, without and with --lenient."""
from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from evaluation.naming import KINDS
from evaluation.report import table
from sim.schema import LEVELS

LENGTHS = ("1", "3", "5", "10")


def both(strict: Sequence[float], lenient: Sequence[float]) -> str:
    """strict > lenient in %, each as the mean of the seeds with the lowest and the highest."""
    def text(values: Sequence[float]) -> str:
        v = [100 * x for x in values]
        return f"{sum(v) / len(v):.1f}" + (f" ({min(v):.1f} to {max(v):.1f})" if len(v) > 1 else "")

    return f"{text(strict)} > {text(lenient)}"


def detail_over_length(models: Mapping) -> tuple[int, int]:
    """In how many runs L1 to L3 costs more than 3 to 10 messages, and how many runs there are."""
    drops = [r["free"]["drops"] for setups in models.values() for r in setups.values()]
    return sum(d["schema"][0] > d["length"][0] for d in drops), len(drops)


def main() -> None:
    a, b = (json.loads((Path(p) / "numbers.json").read_text(encoding="utf-8")) for p in sys.argv[1:3])
    runs = [(kind, m, s) for kind in ("few-shot", "lora") for m in a[kind] for s in a[kind][m]]

    def seeds(found: Mapping, kind: str, m: str, s: str) -> list[dict]:
        return [models[m][s] for models in found["by seed"].get(kind, {}).values()] or [found[kind][m][s]]

    def pair(run: tuple, *path) -> str:
        def values(found: Mapping) -> list[float]:
            out = seeds(found, *run)
            for key in path:
                out = [x[key] for x in out]
            return out
        return both(values(a), values(b))

    def show(title: str, head: Sequence[str], cells) -> None:
        print(f"### {title}\n\n" + table(["results", "model", "setup", *head], [[*run, *cells(run)] for run in runs]))

    points = lambda values: ", ".join(f"{100 * v:+.1f}" for v in values)
    print("# Strict score > lenient score\n\nThe lenient score forgives another split of product and variant, nothing else.")
    print("LoRA: mean of three seeds (lowest to highest). Main grid, in %, own answers if nothing else is said.\n")
    show("Correct carts and whole conversations", ["own answers", "correct history", "whole conversations", "correct after a wrong one"], lambda r: [
        pair(r, "free", "core"), pair(r, "gold", "core"), pair(r, "free", "conversations"), pair(r, "free", "after a wrong cart")])
    show("By level of detail", LEVELS, lambda r: [pair(r, "free", "levels", x) for x in LEVELS])
    show("By number of messages", LENGTHS, lambda r: [pair(r, "free", "lengths", x) for x in LENGTHS])
    limits = lambda found, r, x: "/".join(str(v) for v in found[r[0]][r[1]][r[2]]["free"]["limits"][x].values())
    names = [f"{level} {refs}" for level in LEVELS for refs in ("explicit", "mixed")]
    show("Most messages with at least 90/95/99% at every length up to there (LoRA: from the means)", names, lambda r: [
        f"{limits(a, r, x)} > {limits(b, r, x)}" for x in names])
    show("What each difficulty costs, in points", ["3 to 10 messages", "L1 to L3", "explicit to mixed references"], lambda r: [
        pair(r, "free", "drops", x, 0) for x in ("length", "schema", "references")])
    print("### Runs where L1 to L3 costs more than 3 to 10 messages\n")
    groups = [("few-shot", lambda f: f["few-shot"])] + [(f"lora, seed {n}", lambda f, n=n: f["by seed"]["lora"][n]) for n in a["by seed"]["lora"]]
    groups.append(("lora, means", lambda f: f["lora"]))
    print(table(["results", "strict", "lenient"], [[name, *("{} of {}".format(*detail_over_length(get(f))) for f in (a, b))] for name, get in groups]))
    print("### Setups compared, in points (every seed)\n")
    print(table(["results", "model", "pair", "strict", "lenient"], [
        [kind, m, p, *(f"{100 * f['setups'][kind][m][p]['difference']:+.1f}" + (f" ({points(f['setups'][kind][m][p]['by seed'])})" if kind == "lora" else "") for f in (a, b))]
        for kind in ("few-shot", "lora") for m in a["setups"][kind] for p in a["setups"][kind][m]]))
    print("### LoRA against few-shot, in points (every seed)\n")

    def gain(found: Mapping, m: str, s: str) -> str:
        base = found["few-shot"][m][s]["free"]["core"]
        values = [r["free"]["core"] - base for r in seeds(found, "lora", m, s)]
        return f"{points([sum(values) / len(values)])} ({points(values)})"

    print(table(["model", "setup", "strict", "lenient"], [[m, s, gain(a, m, s), gain(b, m, s)] for kind, m, s in runs if kind == "lora"]))
    for mode, name in (("free", "own answers"), ("gold", "correct history")):
        mean = lambda f, r, n: f"{100 * f[r[0]][r[1]][r[2]][mode]['by message'][n]:.1f}"
        show(f"By message in 10-message conversations, {name} (LoRA: means)", [str(n) for n in range(1, 11)], lambda r: [
            f"{mean(a, r, n)} > {mean(b, r, n)}" for n in range(10)])
    counts = lambda r: a[r[0]][r[1]][r[2]]["free"]["mistakes"]
    share = lambda r, k: 100 * counts(r).get(k, 0) / sum(counts(r).values())
    show("Kinds of carts, % of messages (LoRA: means)", KINDS, lambda r: [f"{share(r, k):.1f}" for k in KINDS])
    show("The same, % of the wrong carts", KINDS[1:], lambda r: [f"{100 * share(r, k) / (100 - share(r, KINDS[0])):.1f}" for k in KINDS[1:]])


if __name__ == "__main__":
    main()
