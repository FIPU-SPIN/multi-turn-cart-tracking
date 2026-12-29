"""Time and energy of a model, one request at a time: python3 -m evaluation.cost DATA --model NAME --out FOLDER

100 conversations of 10 messages, own answers. The prefix cache of vLLM is on, as in the other runs and as a chat
service would have it. The first conversations are played before the measurement and not counted.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from itertools import chain, zip_longest
from pathlib import Path

from evaluation.prompts import SETUPS
from evaluation.run import MODELS, about_file, benchmark_of, facts, load_model
from evaluation.runner import Answer, Model, run_setup
from writer.work import load_rows, save_rows

CONVERSATIONS, WARM_UP = 100, 6


def chosen(rows: Sequence[dict], n: int) -> list[dict]:
    """The first n conversations of 10 messages, taken in turn from every cell of the main grid."""
    cells = defaultdict(list)
    for row in rows:
        cell = row["conversation"]["id"].rsplit("-", 1)[0]
        if cell.startswith("core-t10-"):
            cells[cell].append(row)
    return [row for row in chain.from_iterable(zip_longest(*cells.values())) if row][:n]


class Meter:
    """A model that notes the seconds and joules of every request."""

    def __init__(self, model: Model, energy: Callable[[], float], clock: Callable[[], float] = time.perf_counter) -> None:
        self.model, self.energy, self.clock = model, energy, clock
        self.log: list[dict] = []

    def __call__(self, chats: list[list[dict]]) -> list[Answer]:
        if len(chats) != 1:
            raise ValueError("one request at a time")
        joules, start = self.energy(), self.clock()
        answers = self.model(chats)
        seconds = self.clock() - start
        self.log.append({"seconds": seconds, "joules": self.energy() - joules, "cached": answers[0].cached})
        return answers


def measure(rows: Sequence[dict], setup: str, meter: Meter, shown: bool = True) -> list[dict]:
    """The results of run_setup, with the cost of every message."""
    out = []
    for row in rows:
        meter.log = []
        [result] = run_setup([row], setup, "free", meter, shown)
        for turn, cost in zip(result["turns"], meter.log, strict=True):
            turn.update(cost)
        out.append(result)
    return out


def gpu_energy() -> Callable[[], float]:
    """Reads the energy counter of the GPU of this job, in joules."""
    import pynvml
    import torch

    pynvml.nvmlInit()
    uuid = str(torch.cuda.get_device_properties(0).uuid)
    gpu = pynvml.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith("GPU-") else f"GPU-{uuid}")
    return lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(gpu) / 1000


def main() -> None:
    parser = argparse.ArgumentParser(prog="evaluation.cost")
    parser.add_argument("data", type=Path)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--conversations", type=int, default=CONVERSATIONS)
    parser.add_argument("--trained", type=Path, help="folder with the merged weights of a model trained for --setup")
    parser.add_argument("--setup", choices=SETUPS)
    parser.add_argument("--adapter", type=Path, help="where the merged weights came from, for the record")
    args = parser.parse_args()
    if args.trained and not (args.setup and args.adapter):
        parser.error("--trained needs --setup and --adapter")
    benchmark = benchmark_of(args.data)
    picked = chosen(load_rows(args.data), args.conversations + WARM_UP)
    rows, warm_up = picked[: args.conversations], picked[args.conversations :]
    args.out.mkdir(parents=True, exist_ok=True)
    file = lambda setup: args.out / f"{args.model}-{setup}.jsonl"
    setups = [s for s in ([args.setup] if args.setup else SETUPS) if not file(s).exists()]
    if not setups:
        print("everything is there already")
        return
    shown = args.trained is None
    model, about = load_model(args.model, args.trained)
    energy = gpu_energy()
    time.sleep(5)
    idle = energy()
    time.sleep(10)
    about |= facts(args.data, benchmark, setups, shown)
    about |= {"conversations": len(rows), "warm_up": len(warm_up), "idle_watts": (energy() - idle) / 10}
    if args.trained:
        about["adapter"] = str(args.adapter)
    about_file(args.out, args.model, args.setup if args.trained else None).write_text(json.dumps(about, indent=1) + "\n", encoding="utf-8")
    meter = Meter(model, energy)
    for setup in setups:
        measure(warm_up, setup, meter, shown)
        results = measure(rows, setup, meter, shown)
        save_rows(file(setup), results)
        turns = [t for r in results for t in r["turns"]]
        mean = {k: round(sum(t[k] or 0 for t in turns) / len(turns), 3) for k in ("seconds", "joules", "prompt_tokens", "cached", "tokens")}
        print(f"{args.model} {setup}: {len(turns)} messages, means {mean}", flush=True)
        if mean["joules"] <= 0 or not mean["tokens"]:
            raise SystemExit("nothing was measured")


if __name__ == "__main__":
    main()
