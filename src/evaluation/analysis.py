"""All numbers of the final analysis: python3 -m evaluation.analysis DATA OUT few-shot=FOLDER lora=FOLDER

Writes OUT/numbers.json, which the figures are drawn from, and OUT/analysis.md.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from evaluation import naming, score
from evaluation.prompts import SETUPS
from evaluation.report import table
from evaluation.run import MODELS, MODES
from evaluation.tables import by_talk, interval, successes
from sim.conversation import conversation_from_dict
from sim.schema import ATTRIBUTE_FIELDS, LEVELS, Cart, cart_from_json
from writer.work import load_rows

LENGTHS = (1, 3, 5, 10)
REFERENCES = ("explicit", "mixed")
LINES = (0.90, 0.95, 0.99)
FIELDS = ("product", "quantity", "unit", *ATTRIBUTE_FIELDS)


def limit(shares: Mapping[int, float], line: float) -> int:
    """The most messages up to which every length is at or above the line. 0: not even the shortest."""
    longest = 0
    for length in sorted(shares):
        if shares[length] < line:
            break
        longest = length
    return longest


def alive(scored: Sequence[dict]) -> list[float]:
    """Share of conversations without any wrong cart up to each message. All must be equally long."""
    talks = [[s["correct"] for s in talk] for talk in by_talk(scored).values()]
    return [sum(all(t[:n]) for t in talks) / len(talks) for n in range(1, len(talks[0]) + 1)]


def drops(cells: Mapping[tuple[int, str, str], Sequence[tuple[int, int]]], n: int = 1000) -> dict[str, tuple[float, float, float]]:
    """What each kind of difficulty costs over its whole range, with a 95% interval from drawing conversations again.
    cells: (messages, level, references) to (correct carts, carts) of every conversation."""
    ends = {
        "length": (0, min(k[0] for k in cells), max(k[0] for k in cells)),
        "schema": (1, LEVELS[0], LEVELS[-1]), "references": (2, *REFERENCES),
    }

    def value(shares: Mapping) -> dict[str, float]:
        mean = lambda place, end: (lambda v: sum(v) / len(v))([s for k, s in shares.items() if k[place] == end])
        return {name: mean(place, easy) - mean(place, hard) for name, (place, easy, hard) in ends.items()}

    share = lambda talks: sum(right for right, _ in talks) / sum(size for _, size in talks)
    rng = random.Random(0)
    drawn = [value({k: share(rng.choices(talks, k=len(talks))) for k, talks in cells.items()}) for _ in range(n)]
    out = {}
    for name, middle in value({k: share(talks) for k, talks in cells.items()}).items():
        values = sorted(d[name] for d in drawn)
        out[name] = (middle, values[int(0.025 * n)], values[int(0.975 * n) - 1])
    return out


def field_f1(pairs: Iterable[tuple[Cart, Cart]]) -> dict[str, float | None]:
    """F1 of every field over (correct cart, cart of the model). A value counts together with its product. Null is no value."""
    right, wanted, given = Counter(), Counter(), Counter()
    for gold, cart in pairs:
        for field in FIELDS:
            a, b = (Counter(v for line in c if (v := _value(line, field))) for c in (gold, cart))
            right[field] += (a & b).total()
            wanted[field] += a.total()
            given[field] += b.total()
    return {f: 2 * right[f] / (wanted[f] + given[f]) if wanted[f] else None for f in FIELDS}


def _value(line, field: str) -> tuple | None:
    if field == "product":
        return (line.product,)
    value = getattr(line.attributes, field) if field in ATTRIBUTE_FIELDS else getattr(line, field)
    return None if value is None else (line.product, value)


def _share(scored: Sequence[dict]) -> float | None:
    return sum(s["correct"] for s in scored) / len(scored) if scored else None


def _split(cell: str) -> tuple[int, str, str]:
    _, length, level, references = cell.split("-")
    return int(length[1:]), level, references


def _free(rows: Sequence[dict], results: Sequence[dict]) -> dict:
    scored = score.turns(rows, results)
    cells = defaultdict(list)
    for s in scored:
        cells[s["cell"]].append(s)
    core = [s for s in scored if s["cell"].startswith("core-")]
    grid = {c: _share(v) for c, v in cells.items() if c.startswith("core-")}
    by_shape = {_split(c): share for c, share in grid.items()}
    talks = {
        _split(c): [(sum(s["correct"] for s in t), len(t)) for t in by_talk(v).values()]
        for c, v in cells.items() if c.startswith("core-") and _split(c)[0] > 1
    }
    long = [s for s in core if "-t10-" in s["cell"]]
    by_id = {r["conversation"]["id"]: conversation_from_dict(r["conversation"]) for r in rows}
    pairs = defaultdict(list)
    for result in results:
        conv = by_id[result["id"]]
        if conv.id.startswith("core-"):
            pairs[conv.spec.level] += [
                (turn.cart, cart_from_json(got["cart"], conv.spec.level)) for turn, got in zip(conv.turns, result["turns"], strict=True)
            ]
    good = successes(core)
    return {
        "all": _share(scored), "core": _share(core), "core interval": interval(core), "conversations": sum(good) / len(good),
        "cells": {c: _share(v) for c, v in cells.items()},
        "limits": {
            f"{level} {refs}": {
                f"{line:.2f}": limit({n: by_shape[n, level, "explicit" if n == 1 else refs] for n in LENGTHS}, line) for line in LINES
            } for level in LEVELS for refs in REFERENCES
        },
        "drops": drops(talks), "alive": alive(long), "by message": _by_message(long),
        "f1": {level: field_f1(pairs[level]) for level in LEVELS},
        "mistakes": naming.count(rows, results)["main grid"],
    }


def _by_message(long: Sequence[dict]) -> list[float]:
    return [_share([s for s in long if s["turn"] == n]) for n in range(1, 11)]


def _gold(rows: Sequence[dict], results: Sequence[dict]) -> dict:
    scored = score.turns(rows, results)
    made = {}
    for level in ("L2", "L3"):
        part = [s for s in scored if f"-{level}-" in s["cell"]]
        made[level] = sum(s["made_up"] for s in part) / sum(s["unsaid"] for s in part)
    return {
        "core": _share(scored), "by message": _by_message([s for s in scored if "-t10-" in s["cell"]]), "made up": made,
        "kinds": {k: _share([s for s in scored if s["kind"] == k]) for k in dict.fromkeys(s["kind"] for s in scored)},
    }


def _job(job: tuple[Path, Path, str]) -> dict:
    data, file, mode = job
    return (_free if mode == "free" else _gold)(load_rows(data), load_rows(file))


def main() -> None:
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    folders = dict(a.split("=", 1) for a in sys.argv[3:])
    jobs = [
        (kind, m, s, mode, path) for kind, folder in folders.items() for m in MODELS for s in SETUPS for mode in MODES
        if (path := Path(folder) / f"{m}-{s}-{mode}.jsonl").exists()
    ]
    found: dict = {kind: defaultdict(lambda: defaultdict(dict)) for kind in folders}
    with ProcessPoolExecutor(16) as pool:
        for (kind, m, s, mode, _), numbers in zip(jobs, pool.map(_job, [(data, j[4], j[3]) for j in jobs]), strict=True):
            found[kind][m][s][mode] = numbers
    out.mkdir(parents=True, exist_ok=True)
    (out / "numbers.json").write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    (out / "analysis.md").write_text(report(found), encoding="utf-8")


def report(found: Mapping) -> str:
    runs = [(kind, m, s, r["free"]) for kind, models in found.items() for m, setups in models.items() for s, r in setups.items()]
    points = lambda d: f"{100 * d[0]:+.1f} ({100 * d[1]:+.1f} to {100 * d[2]:+.1f})"
    percent = lambda v: "-" if v is None else f"{100 * v:.1f}%"
    parts = [
        "### Most messages with at least 90 / 95 / 99% correct carts at every length up to there (0: not even one message)\n\n" + table(
            ["results", "model", "setup", *(f"{l} {r}" for l in LEVELS for r in REFERENCES)],
            [[kind, m, s, *(" / ".join(str(v) for v in f["limits"][f"{l} {r}"].values()) for l in LEVELS for r in REFERENCES)] for kind, m, s, f in runs],
        ),
        "### What each difficulty costs, in points (3 to 10 messages, L1 to L3, explicit to mixed references)\n\n" + table(
            ["results", "model", "setup", "length", "schema", "references"],
            [[kind, m, s, *(points(f["drops"][k]) for k in ("length", "schema", "references"))] for kind, m, s, f in runs],
        ),
        "### 10-message conversations without any wrong cart up to message 1, 3, 5 and 10\n\n" + table(
            ["results", "model", "setup", *map(str, LENGTHS)],
            [[kind, m, s, *(percent(f["alive"][n - 1]) for n in LENGTHS)] for kind, m, s, f in runs],
        ),
        "### F1 of every field at L3, main grid, own answers\n\n" + table(
            ["results", "model", "setup", *FIELDS], [[kind, m, s, *(percent(f["f1"]["L3"][x]) for x in FIELDS)] for kind, m, s, f in runs],
        ),
    ]
    return "\n".join(parts)


if __name__ == "__main__":
    main()
