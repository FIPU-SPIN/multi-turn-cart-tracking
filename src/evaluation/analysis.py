"""All numbers of the final analysis: python3 -m evaluation.analysis DATA OUT few-shot=FOLDER lora=42:FOLDER,43:FOLDER [--lenient]

Writes OUT/numbers.json, which the figures are drawn from, and OUT/analysis.md. With several seeds, "lora" holds their
mean and "by seed" every single one. Intervals come from drawing conversations again, with the answers of all seeds together.
They do not cover how much the result changes from seed to seed. For that, look at the lowest and highest seed.
--lenient counts carts with score.same_words, which forgives another split of product and variant. The main score is strict.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from evaluation import naming, score
from evaluation.prompts import SETUPS
from evaluation.report import table
from evaluation.run import MODELS, MODES
from evaluation.tables import by_talk, interval_of, recovery, successes
from sim.cart import same_cart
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


def average(values: Sequence):
    """The mean of numbers that are nested in the same way. A name that is missing in one of them counts as 0 there."""
    first = values[0]
    if isinstance(first, Mapping):
        return {k: average([v.get(k, 0) for v in values]) for k in dict.fromkeys(k for v in values for k in v)}
    if isinstance(first, (list, tuple)):
        return [average(v) for v in zip(*values, strict=True)]
    if any(v is None for v in values):
        if all(v is None for v in values):
            return None
        raise ValueError("only some seeds have a value")
    return first if len(values) == 1 else sum(values) / len(values)


def _together(seeds: Sequence[Mapping[str, tuple[int, int]]]) -> dict[str, tuple[int, int]]:
    """(correct carts, carts) of every conversation, all seeds added up."""
    assert all(s.keys() == seeds[0].keys() for s in seeds)
    return {i: (sum(s[i][0] for s in seeds), sum(s[i][1] for s in seeds)) for i in seeds[0]}


def combine(runs: Sequence[dict]) -> dict:
    """One run from the runs of all seeds: means, and limits, drops and intervals made from the means."""
    out = average([{k: v for k, v in run.items() if k != "talks"} for run in runs])
    talks = _together([run["talks"] for run in runs])
    by_shape = {_split(c): share for c, share in out["cells"].items() if c.startswith("core-")}
    groups = defaultdict(list)
    for i, talk in talks.items():
        shape = _split(i.rsplit("-", 1)[0])
        if shape[0] > 1:
            groups[shape].append(talk)
    out["core interval"] = interval_of(list(talks.values()))
    out["limits"] = {
        f"{level} {refs}": {
            f"{line:.2f}": limit({n: by_shape[n, level, "explicit" if n == 1 else refs] for n in LENGTHS}, line) for line in LINES
        } for level in LEVELS for refs in REFERENCES
    }
    out["drops"] = drops(groups)
    return out


def compare(a: Sequence[Mapping], b: Sequence[Mapping], n: int = 1000) -> dict:
    """How many more carts b has right than a, for every seed and for all, with a 95% interval from drawing the same
    conversations for both. a, b: for every seed, (correct carts, carts) of every conversation."""
    share = lambda talks: sum(right for right, _ in talks) / sum(size for _, size in talks)
    by_seed = [share(y.values()) - share(x.values()) for x, y in zip(a, b, strict=True)]
    x, y = _together(a), _together(b)
    pairs = [(y[i][0] - x[i][0], x[i][1]) for i in x]
    rng = random.Random(0)
    values = sorted(share(rng.choices(pairs, k=len(pairs))) for _ in range(n))
    return {"difference": share(pairs), "interval": (values[int(0.025 * n)], values[int(0.975 * n) - 1]), "by seed": by_seed}


def seed_folders(text: str) -> dict[str, str]:
    """42:FOLDER,43:FOLDER to folders by seed. A folder alone has no seed."""
    return dict(part.split(":", 1) if ":" in part else ("", part) for part in text.split(","))


def _share(scored: Sequence[dict]) -> float | None:
    return sum(s["correct"] for s in scored) / len(scored) if scored else None


def _split(cell: str) -> tuple[int, str, str]:
    _, length, level, references = cell.split("-")
    return int(length[1:]), level, references


def by_length(core: Sequence[dict]) -> dict[int, float]:
    """Share of correct carts by the number of messages in the conversation."""
    marks = defaultdict(list)
    for s in core:
        marks[_split(s["cell"])[0]].append(s["correct"])
    return {n: sum(v) / len(v) for n, v in sorted(marks.items())}


def _free(rows: Sequence[dict], results: Sequence[dict], same: Callable[[Cart, Cart], bool]) -> dict:
    scored = score.turns(rows, results, same)
    cells = defaultdict(list)
    for s in scored:
        cells[s["cell"]].append(s)
    core = [s for s in scored if s["cell"].startswith("core-")]
    long = [s for s in core if "-t10-" in s["cell"]]
    by_id = {r["conversation"]["id"]: conversation_from_dict(r["conversation"]) for r in rows}
    pairs = defaultdict(list)
    for result in results:
        conv = by_id[result["id"]]
        if conv.id.startswith("core-"):
            pairs[conv.spec.level] += [
                (turn.cart, cart_from_json(got["cart"], conv.spec.level)) for turn, got in zip(conv.turns, result["turns"], strict=True)
            ]
    good, after = successes(core), recovery(core)
    return {
        "all": _share(scored), "core": _share(core), "core interval": None, "conversations": sum(good) / len(good),
        "levels": {level: _share([s for s in core if f"-{level}-" in s["cell"]]) for level in LEVELS},
        "lengths": by_length(core),
        "after a wrong cart": after[0] / after[1] if after[1] else None,
        "cells": {c: _share(v) for c, v in cells.items()},
        "limits": None, "drops": None, "alive": alive(long), "by message": _by_message(long),
        "f1": {level: field_f1(pairs[level]) for level in LEVELS},
        "mistakes": naming.count(rows, results)["main grid"],
        "talks": {i: (sum(s["correct"] for s in t), len(t)) for i, t in by_talk(core).items()},
    }


def _by_message(long: Sequence[dict]) -> list[float]:
    return [_share([s for s in long if s["turn"] == n]) for n in range(1, 11)]


def _gold(rows: Sequence[dict], results: Sequence[dict], same: Callable[[Cart, Cart], bool]) -> dict:
    scored = score.turns(rows, results, same)
    made = {}
    for level in ("L2", "L3"):
        part = [s for s in scored if f"-{level}-" in s["cell"]]
        made[level] = sum(s["made_up"] for s in part) / sum(s["unsaid"] for s in part)
    return {
        "core": _share(scored), "by message": _by_message([s for s in scored if "-t10-" in s["cell"]]), "made up": made,
        "kinds": {k: _share([s for s in scored if s["kind"] == k]) for k in dict.fromkeys(s["kind"] for s in scored)},
    }


def _job(job: tuple[Path, Path, str, bool]) -> dict:
    data, file, mode, lenient = job
    return (_free if mode == "free" else _gold)(load_rows(data), load_rows(file), score.same_words if lenient else same_cart)


def main() -> None:
    lenient, args = "--lenient" in sys.argv, [a for a in sys.argv[1:] if a != "--lenient"]
    data, out = Path(args[0]), Path(args[1])
    folders = {kind: seed_folders(text) for kind, text in (a.split("=", 1) for a in args[2:])}
    jobs = {
        (kind, m, s, mode, seed): (data, path, mode, lenient) for kind, seeds in folders.items() for m in MODELS for s in SETUPS
        for mode in MODES for seed, folder in seeds.items() if (path := Path(folder) / f"{m}-{s}-{mode}.jsonl").exists()
    }
    runs = defaultdict(dict)
    with ProcessPoolExecutor(16) as pool:
        for (*run, seed), numbers in zip(jobs, pool.map(_job, jobs.values()), strict=True):
            runs[tuple(run)][seed] = numbers
        assert all(r.keys() == folders[run[0]].keys() for run, r in runs.items()), "a seed is missing"
        todo = {(run, seed): [r[seed]] if seed else list(r.values()) for run, r in runs.items() for seed in ("", *filter(None, r))}
        free = [k for k in todo if k[0][3] == "free"]
        done = {k: average(v) for k, v in todo.items() if k[0][3] == "gold"}
        done |= zip(free, pool.map(combine, [todo[k] for k in free]), strict=True)
        talks = {run[:3]: [x["talks"] for x in r.values()] for run, r in runs.items() if run[3] == "free"}
        pairs = [(kind, m, a, b) for kind, m, a in talks for b in SETUPS if b > a and (kind, m, b) in talks]
        found_pairs = list(pool.map(compare, [talks[k, m, a] for k, m, a, _ in pairs], [talks[k, m, b] for k, m, _, b in pairs]))
    tree = lambda: defaultdict(tree)
    found = {**{kind: tree() for kind in folders}, "by seed": tree(), "setups": tree()}
    for ((kind, m, s, mode), seed), numbers in done.items():
        (found["by seed"][kind][seed] if seed else found[kind])[m][s][mode] = numbers
    for (kind, m, a, b), numbers in zip(pairs, found_pairs, strict=True):
        found["setups"][kind][m][f"{b} - {a}"] = numbers
    out.mkdir(parents=True, exist_ok=True)
    (out / "numbers.json").write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    (out / "analysis.md").write_text(report(found), encoding="utf-8")


def report(found: Mapping) -> str:
    kinds = [kind for kind in found if kind not in ("by seed", "setups")]
    runs = [(kind, m, s, r["free"]) for kind in kinds for m, setups in found[kind].items() for s, r in setups.items()]
    points = lambda d: f"{100 * d[0]:+.1f} ({100 * d[1]:+.1f} to {100 * d[2]:+.1f})"
    percent = lambda v: "-" if v is None else f"{100 * v:.1f}%"

    def spread(kind: str, m: str, s: str, mode: str, field: str) -> str:
        """The mean, and the lowest and highest seed if there are several."""
        seeds = [models[m][s][mode][field] for models in found["by seed"].get(kind, {}).values()]
        extra = f" ({100 * min(seeds):.1f} to {100 * max(seeds):.1f})" if seeds else ""
        return percent(found[kind][m][s][mode][field]) + extra

    parts = [
        "Numbers with several seeds are means. In brackets: the lowest and the highest seed, if nothing else is said.\n",
        "### Main grid: messages with a fully correct cart\n\n" + table(
            ["results", "model", "setup", "own answers", "95% interval (conversations)", "correct history", "whole conversations", "correct after a wrong one"],
            [[kind, m, s, spread(kind, m, s, "free", "core"), " to ".join(percent(v) for v in f["core interval"]), spread(kind, m, s, "gold", "core"),
              spread(kind, m, s, "free", "conversations"), spread(kind, m, s, "free", "after a wrong cart")] for kind, m, s, f in runs],
        ),
        "### Setups compared, main grid, own answers, in points\n\n" + table(
            ["results", "model", "pair", "difference (95% interval, conversations)", "every seed"],
            [[kind, m, pair, points((d["difference"], *d["interval"])), ", ".join(f"{100 * v:+.1f}" for v in d["by seed"])]
             for kind, models in found["setups"].items() for m, pairs in models.items() for pair, d in pairs.items()],
        ),
        "### Main grid by level of detail, own answers\n\n" + table(
            ["results", "model", "setup", *LEVELS], [[kind, m, s, *(percent(f["levels"][l]) for l in LEVELS)] for kind, m, s, f in runs],
        ),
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
