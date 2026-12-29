"""The results on the benchmark as Markdown: python3 -m evaluation.tables DATA FOLDER"""
from __future__ import annotations

import math
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path

from evaluation import score
from evaluation.prompts import SETUPS
from evaluation.report import table
from evaluation.run import MODELS, MODES
from sim.cells import CORRECTIONS
from sim.schema import LEVELS
from writer.work import load_rows

BASE_CELL = "core-t5-L2-mixed"


def share(scored: Sequence[dict]) -> str:
    return f"{100 * sum(s['correct'] for s in scored) / len(scored):.1f}%" if scored else "-"


def by_talk(scored: Sequence[dict]) -> dict[str, list[dict]]:
    talks = defaultdict(list)
    for s in scored:
        talks[s["id"]].append(s)
    return talks


def successes(scored: Sequence[dict]) -> list[bool]:
    return [all(s["correct"] for s in talk) for talk in by_talk(scored).values()]


def interval(scored: Sequence[dict], n: int = 1000) -> tuple[float, float]:
    """95% interval of the share of correct turns, from drawing whole conversations again."""
    return interval_of([(sum(s["correct"] for s in talk), len(talk)) for talk in by_talk(scored).values()], n)


def interval_of(talks: Sequence[tuple[int, int]], n: int = 1000) -> tuple[float, float]:
    """The same from (correct carts, carts) of every conversation."""
    rng = random.Random(0)
    values = []
    for _ in range(n):
        drawn = rng.choices(talks, k=len(talks))
        values.append(sum(right for right, _ in drawn) / sum(turns for _, turns in drawn))
    values.sort()
    return values[int(0.025 * n)], values[int(0.975 * n) - 1]


def recovery(scored: Sequence[dict]) -> tuple[int, int]:
    """How many carts are correct right after a wrong one, and how many follow a wrong one."""
    after = [b["correct"] for talk in by_talk(scored).values() for a, b in zip(talk, talk[1:]) if not a["correct"]]
    return sum(after), len(after)


def mcnemar(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Exact two-sided test on pairs."""
    only_a = sum(x and not y for x, y in zip(a, b, strict=True))
    only_b = sum(y and not x for x, y in zip(a, b, strict=True))
    n, k = only_a + only_b, min(only_a, only_b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def holm(values: Sequence[float]) -> list[float]:
    adjusted, highest = [0.0] * len(values), 0.0
    for rank, n in enumerate(sorted(range(len(values)), key=lambda n: values[n])):
        highest = max(highest, min(1.0, values[n] * (len(values) - rank)))
        adjusted[n] = highest
    return adjusted


def main() -> None:
    data, folder = Path(sys.argv[1]), Path(sys.argv[2])
    rows = load_rows(data)
    size = Counter(r["conversation"]["id"].startswith("core-") for r in rows)
    found = {}
    for m in MODELS:
        for s in SETUPS:
            for mode in MODES:
                path = folder / f"{m}-{s}-{mode}.jsonl"
                if path.exists():
                    results = load_rows(path)
                    assert len(results) == (len(rows) if mode == "free" else size[True]), path
                    found[m, s, mode] = score.turns(rows, results)
    free = {(m, s): scored for (m, s, mode), scored in found.items() if mode == "free"}
    gold = {(m, s): scored for (m, s, mode), scored in found.items() if mode == "gold"}
    core = {k: [t for t in scored if t["cell"].startswith("core-")] for k, scored in free.items()}
    cell = {k: defaultdict(list) for k in free}
    for k, scored in free.items():
        for t in scored:
            cell[k][t["cell"]].append(t)

    print("\n### Main grid: messages with a fully correct cart\n")
    lines = []
    for k, scored in core.items():
        low, high = interval(scored)
        good, wrong = successes(scored), recovery(scored)
        lines.append([
            *k, f"{share(scored)} ({100 * low:.1f}-{100 * high:.1f})", share(gold.get(k, [])),
            f"{100 * sum(good) / len(good):.1f}%", f"{100 * wrong[0] / wrong[1]:.1f}%" if wrong[1] else "-",
        ])
    print(table(["model", "setup", "own answers (95%)", "correct history", "whole conversations", "correct after a wrong one"], lines))

    print("\n### Whole conversations, setups compared (exact McNemar, Holm)\n")
    pairs = [(m, a, b) for m in MODELS for a, b in combinations(SETUPS, 2) if (m, a) in core and (m, b) in core]
    good = {k: successes(scored) for k, scored in core.items()}
    values = holm([mcnemar(good[m, a], good[m, b]) for m, a, b in pairs])
    print(table(["model", "pair", "difference in points", "p"], [
        [m, f"{b} - {a}", f"{100 * (sum(good[m, b]) - sum(good[m, a])) / len(good[m, a]):+.1f}", f"{p:.3g}"]
        for (m, a, b), p in zip(pairs, values)
    ]))

    grid = [f"t1-{level}-explicit" for level in LEVELS]
    grid += [f"t{t}-{level}-{refs}" for t in (3, 5, 10) for level in LEVELS for refs in ("explicit", "mixed")]
    for s in SETUPS:
        models = [m for m in MODELS if (m, s) in free]
        print(f"\n### Difficulty map, setup {s}, own answers\n")
        print(table(["cell", *models], [[g, *(share(cell[m, s][f"core-{g}"]) for m in models)] for g in grid]))

    other = [f"corr-{target}-{where}" for target, where in CORRECTIONS] + ["ops-2-3", "ops-4-5", "seen"]
    print("\n### Corrections, several operations and training products (5 messages, L2, mixed)\n")
    print(table(["model", "setup", "base", *other], [[*k, share(c[BASE_CELL]), *(share(c[o]) for o in other)] for k, c in cell.items()]))

    print("\n### Noise, against the same clean conversations (L2)\n")
    head, plan = [], []
    for t in (1, 3, 5, 10):
        source = f"core-t{t}-L2-{'explicit' if t == 1 else 'mixed'}"
        head += [f"{t}: clean", f"{t}: typing", f"{t}: spoken"]
        plan += [source, f"noise1-t{t}", f"noise2-t{t}"]
    print(table(["model", "setup", *head], [[*k, *(share(c[p]) for p in plan)] for k, c in cell.items()]))

    for name, group in (("own answers", core), ("correct history", gold)):
        print(f"\n### By message number, 10-message conversations, {name}\n")
        print(table(["model", "setup", *map(str, range(1, 11))], [
            [*k, *(share([t for t in scored if t["turn"] == n and "-t10-" in t["cell"]]) for n in range(1, 11))]
            for k, scored in group.items()
        ]))

    if gold:
        kinds = [kind for kind, _ in Counter(t["kind"] for t in next(iter(gold.values()))).most_common()]
        print("\n### By kind of reference, from correct history\n")
        print(table(["model", "setup", *kinds], [
            [*k, *(share([t for t in scored if t["kind"] == kind]) for kind in kinds)] for k, scored in gold.items()
        ]))
        print("\n### Errors from correct history, and values the user never said\n")
        lines = []
        for k, scored in gold.items():
            made = []
            for level in ("L2", "L3"):
                part = [t for t in scored if f"-{level}-" in t["cell"]]
                made.append(f"{100 * sum(t['made_up'] for t in part) / max(1, sum(t['unsaid'] for t in part)):.2f}%")
            errors = Counter(t["error"] for t in scored if t["error"])
            lines.append([*k, *made, ", ".join(f"{e} {n}" for e, n in errors.most_common())])
        print(table(["model", "setup", "made up L2", "made up L3", "errors"], lines))


if __name__ == "__main__":
    main()
