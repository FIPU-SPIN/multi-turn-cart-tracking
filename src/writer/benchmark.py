"""Builds and freezes the test set: python3 -m writer.benchmark 1.0 --seed 2028

One file, test.jsonl, with every cell in the order of sim.cells, and a manifest with its hash.
A frozen version is never changed. A mistake found later gets a new version.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

from sim.catalog import load_catalog
from sim.cells import TEST_CELLS, Cell, build_cells
from sim.cli import _git_commit
from writer import bank, work
from writer.noise import known_words
from writer.prompts import ROOT
from writer.run import BANK_WRITER

SENTENCES = "test"


def build(out: Path, version: str, seed: int, cells: Sequence[Cell] = TEST_CELLS, processes: int = 16) -> None:
    out.mkdir(parents=True)
    with Pool(processes) as pool:
        clean = [cell for cell in cells if cell.source is None]
        done = dict(zip([c.name for c in clean], pool.starmap(_clean, [(c, seed) for c in clean], 1), strict=True))
        noisy = [cell for cell in cells if cell.source]
        copies = pool.starmap(_noisy, [(c, done[c.source], seed) for c in noisy], 1)
        done.update(zip([c.name for c in noisy], copies, strict=True))
    rows = [row for cell in cells for row in done[cell.name]]
    work.save_rows(out / "test.jsonl", rows)
    manifest = {
        "version": version, "seed": seed, "sha256": _hash(out / "test.jsonl"),
        "conversations": len(rows), "messages": sum(len(r["messages"]) for r in rows), "cells": len(cells),
        "writer": BANK_WRITER, "sentences": f"data/sentences/{SENTENCES}.json",
        "sentences_sha256": _hash(ROOT / f"data/sentences/{SENTENCES}.json"),
        "git_commit": _git_commit(), "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def verify(folder: Path) -> list[str]:
    """What is wrong with a frozen benchmark. Empty: nothing."""
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if _hash(folder / "test.jsonl") != manifest["sha256"]:
        return ["test.jsonl is not the file that was frozen"]
    rows = work.load_rows(folder / "test.jsonl")
    counts = (len(rows), sum(len(r["messages"]) for r in rows))
    return [] if counts == (manifest["conversations"], manifest["messages"]) else [f"wrong counts {counts}"]


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _catalogs():
    return {name: load_catalog(ROOT / f"data/catalog/{name}.json") for name in ("train", "heldout")}


def _products(cell: Cell) -> dict:
    return {product.name: product for product in _catalogs()[cell.products]}


def _clean(cell: Cell, seed: int) -> list[dict]:
    """Each cell uses the sentences evenly by itself, so cells do not differ in their wording."""
    catalogs = _catalogs()
    rows = work.new_rows(build_cells([cell], catalogs["train"], catalogs["heldout"], seed))
    bank.fill(rows, bank.load_bank(SENTENCES), _products(cell), seed)
    return rows


def _noisy(cell: Cell, source: list[dict], seed: int) -> list[dict]:
    known = known_words([product for catalog in _catalogs().values() for product in catalog])
    rows = work.noisy_rows(source, cell.noise_tier, known, seed)
    for number, row in enumerate(rows, start=1):
        row["conversation"]["id"] = f"{cell.name}-{number:04d}"
    if cell.noise_tier == 2:
        bank.fill_spoken(rows, bank.load_bank(SENTENCES), _products(cell), seed)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(prog="writer.benchmark")
    parser.add_argument("version")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or ROOT / f"data/benchmark-{args.version}"
    build(out, args.version, args.seed)
    print((out / "manifest.json").read_text())


if __name__ == "__main__":
    main()
