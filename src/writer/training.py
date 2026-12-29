"""Builds the training and validation sets: python3 -m writer.training 1.0 --seed 2029

Conversations of every kind (sim.cells.build_train_val) with training products and training sentences.
A third each is clean, has typing errors (tier 1) or is spoken (tier 2).
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

from sim.cells import TRAIN_SIZE, VAL_SIZE, build_train_val
from sim.cli import _git_commit
from writer import bank, work
from writer.benchmark import _catalogs, _hash
from writer.noise import known_words
from writer.prompts import ROOT
from writer.run import BANK_WRITER

SENTENCES = "train"
PART = 100  # conversations written together. Fixed, so the number of processes changes nothing.


def build(out: Path, version: str, seed: int, sizes: tuple[int, int] = (TRAIN_SIZE, VAL_SIZE), processes: int = 16) -> None:
    out.mkdir(parents=True)
    sets = dict(zip(("train.jsonl", "val.jsonl"), build_train_val(_catalogs()["train"], seed, sizes), strict=True))
    counts = {}
    with Pool(processes) as pool:
        for name, convs in sets.items():
            parts = [convs[n : n + PART] for n in range(0, len(convs), PART)]
            rows = [row for part in pool.starmap(_write, [(p, seed) for p in parts], 1) for row in part]
            work.save_rows(out / name, rows)
            counts[name] = {"conversations": len(rows), "messages": sum(len(r["messages"]) for r in rows)}
    manifest = {
        "version": version, "seed": seed, "sha256": {name: _hash(out / name) for name in sets}, "counts": counts,
        "writer": BANK_WRITER, "sentences": f"data/sentences/{SENTENCES}.json",
        "sentences_sha256": _hash(ROOT / f"data/sentences/{SENTENCES}.json"),
        "git_commit": _git_commit(), "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _write(convs: list, seed: int) -> list[dict]:
    catalogs, words = _catalogs(), bank.load_bank(SENTENCES)
    products = {product.name: product for product in catalogs["train"]}
    known = known_words([product for catalog in catalogs.values() for product in catalog])
    rows = work.new_rows(convs)
    bank.fill(rows, words, products, seed)
    for n, row in enumerate(rows):
        tier = row["conversation"]["noise_tier"]
        if tier:
            noisy = work.noisy_rows([row], tier, known, seed)
            if tier == 2:
                bank.fill_spoken(noisy, words, products, seed)
            rows[n] = {"conversation": row["conversation"], "messages": noisy[0]["messages"]}
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(prog="writer.training")
    parser.add_argument("version")
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    out = ROOT / f"data/training-{args.version}"
    build(out, args.version, args.seed)
    print((out / "manifest.json").read_text())


if __name__ == "__main__":
    main()
