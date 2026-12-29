"""The results as Markdown tables: python3 -m evaluation.report DATA FOLDER"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

from evaluation import score
from evaluation.prompts import SETUPS
from evaluation.run import MODELS, MODES
from writer.work import load_rows


def table(head: list[str], lines: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(line) + " |" for line in [head, ["---"] * len(head), *lines]) + "\n"


def percent(scored: list[dict]) -> str:
    return f"{100 * score.summary(scored)["turns"]:.0f}%" if scored else "-"


def main() -> None:
    data, folder = Path(sys.argv[1]), Path(sys.argv[2])
    rows = load_rows(data)
    found = {
        (m, s, mode): score.turns(rows, load_rows(folder / f"{m}-{s}-{mode}.jsonl"))
        for m in MODELS for s in SETUPS for mode in MODES if (folder / f"{m}-{s}-{mode}.jsonl").exists()
    }
    cells = list(dict.fromkeys(s["cell"] for s in next(iter(found.values()))))
    for mode in MODES:
        print(f"\n### Turns with a fully correct cart, {mode} running\n")
        lines = []
        for (m, s, x), scored in found.items():
            if x == mode:
                low, high = score.interval(scored, lambda some: score.summary(some)["turns"])
                by_cell = [percent([t for t in scored if t["cell"] == c]) for c in cells]
                lines.append([m, s, f"{percent(scored)} ({100 * low:.0f}-{100 * high:.0f})", *by_cell, f"{100 * score.summary(scored)["conversations"]:.0f}%"])
        print(table(["model", "setup", "all (95%)", *cells, "whole conversations"], lines))
    kinds = [k for k, _ in Counter(s["kind"] for s in next(iter(found.values()))).most_common()]
    print("\n### By kind of reference, from correct history\n")
    print(table(["model", "setup", *kinds], [
        [m, s, *(percent([t for t in scored if t["kind"] == k]) for k in kinds)]
        for (m, s, x), scored in found.items() if x == "gold"
    ]))
    print("\n### By turn number, 10-turn conversations, free running\n")
    print(table(["model", "setup", *map(str, range(1, 11))], [
        [m, s, *(percent([t for t in scored if t["turn"] == n and "-t10-" in t["cell"]]) for n in range(1, 11))]
        for (m, s, x), scored in found.items() if x == "free"
    ]))
    print("\n### Errors from correct history, and values the user never said\n")
    lines = []
    for (m, s, x), scored in found.items():
        if x == "gold":
            all_ = score.summary(scored)
            lines.append([m, s, f"{100 * (all_["made_up"] or 0):.1f}%", ", ".join(f"{k} {n}" for k, n in all_["errors"].items())])
    print(table(["model", "setup", "made up", "errors"], lines))


if __name__ == "__main__":
    main()
