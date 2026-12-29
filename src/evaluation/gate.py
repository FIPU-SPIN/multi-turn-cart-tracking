"""Stops a job if a trained model did badly on the validation set: python3 -m evaluation.gate DATA RESULTS LEAST"""
from __future__ import annotations

import sys
from pathlib import Path

from evaluation import score
from writer.work import load_rows


def main() -> None:
    data, results, least = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
    rows, found = load_rows(data), load_rows(results)
    if len(found) != len(rows):
        raise SystemExit(f"{results} has {len(found)} of {len(rows)} conversations")
    right = score.summary(score.turns(rows, found))["turns"]
    print(f"{results.stem}: {100 * right:.1f}% of the validation messages have the correct cart", flush=True)
    if right < least:
        raise SystemExit(f"less than {100 * least:.0f}%, stopping")


if __name__ == "__main__":
    main()
