"""Sums up the cost runs: python3 -m evaluation.cost_tables OUT few-shot=FOLDER lora=FOLDER

Writes OUT/cost.json for the figure and OUT/cost.md.
"""
from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from evaluation.prompts import SETUPS
from evaluation.report import table
from evaluation.run import MODELS
from writer.work import load_rows


def summary(results: Sequence[Mapping]) -> dict:
    """Means per message, the middle and the slowest twentieth in seconds, and the mean seconds of each message number."""
    turns = [t for r in results for t in r["turns"]]
    mean = lambda some, field: sum(t[field] or 0 for t in some) / len(some)
    seconds = sorted(t["seconds"] for t in turns)
    by_number = list(zip(*(r["turns"] for r in results), strict=True))
    return {
        **{f: mean(turns, f) for f in ("seconds", "joules", "prompt_tokens", "cached", "tokens")},
        "median seconds": seconds[len(seconds) // 2], "95% seconds": seconds[int(0.95 * len(seconds))],
        "seconds by message": [mean(some, "seconds") for some in by_number],
        "prompt tokens by message": [mean(some, "prompt_tokens") for some in by_number], "messages": len(turns),
    }


def main() -> None:
    out, folders = Path(sys.argv[1]), dict(a.split("=", 1) for a in sys.argv[2:])
    found = {
        kind: {
            m: {s: summary(load_rows(p)) for s in SETUPS if (p := Path(folder) / f"{m}-{s}.jsonl").exists()}
            for m in MODELS if (Path(folder) / f"{m}-A.jsonl").exists()
        } for kind, folder in folders.items()
    }
    (out / "cost.json").write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    head = ["results", "model", "setup", "seconds", "median", "95%", "message 1", "message 10", "joules", "prompt tokens", "from memory", "answer tokens"]
    lines = [
        [kind, m, s, *(f"{c[k]:.2f}" for k in ("seconds", "median seconds", "95% seconds")), f"{c["seconds by message"][0]:.2f}",
         f"{c["seconds by message"][-1]:.2f}", *(f"{c[k]:.0f}" for k in ("joules", "prompt_tokens", "cached", "tokens"))]
        for kind, models in found.items() for m, setups in models.items() for s, c in setups.items()
    ]
    text = "### Cost per message, one request at a time, 100 conversations of 10 messages\n\n" + table(head, lines)
    (out / "cost.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
