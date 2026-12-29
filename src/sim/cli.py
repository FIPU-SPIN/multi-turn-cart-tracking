"""Build datasets and read them: python3 -m sim.cli build ... / python3 -m sim.cli show ..."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from sim.catalog import load_catalog
from sim.cells import PILOT_CELLS, TEST_CELLS, build_cells, build_train_val, describe
from sim.conversation import Conversation, conversation_from_dict, conversation_to_dict


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="sim.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="generate a dataset into a new folder")
    build.add_argument("--split", choices=("pilot", "trainval", "test"), required=True)
    build.add_argument("--train-catalog", type=Path, required=True)
    build.add_argument("--heldout-catalog", type=Path, help="needed for the test split")
    build.add_argument("--seed", type=int, required=True)
    build.add_argument("--out", type=Path, required=True)
    show = commands.add_parser("show", help="print conversations as readable text")
    show.add_argument("file", type=Path)
    show.add_argument("--n", type=int, default=3)
    args = parser.parse_args(argv)
    if args.command == "show":
        _show(args.file, args.n)
        return
    if args.split == "test" and args.heldout_catalog is None:
        parser.error("the test split needs --heldout-catalog")
    if args.out.exists():
        parser.error(f"{args.out} already exists, choose a new folder")
    _build(args)


def _show(path: Path, n: int) -> None:
    with path.open(encoding="utf-8") as rows:
        for _, row in zip(range(n), rows):
            print(describe(conversation_from_dict(json.loads(row))), end="\n\n")


def _build(args: argparse.Namespace) -> None:
    paths = {"train": args.train_catalog, "heldout": args.heldout_catalog}
    paths = {name: path for name, path in paths.items() if path is not None}
    catalogs = {name: load_catalog(path) for name, path in paths.items()}
    train, heldout = catalogs["train"], catalogs.get("heldout", ())
    if args.split == "trainval":
        training, validation = build_train_val(train, args.seed)
        files = {"train.jsonl": training, "val.jsonl": validation}
    else:
        cells = PILOT_CELLS if args.split == "pilot" else TEST_CELLS
        files = {f"{args.split}.jsonl": build_cells(cells, train, heldout, args.seed)}
    contents = {name: _to_jsonl(convs) for name, convs in files.items()}
    manifest = {
        "split": args.split,
        "seed": args.seed,
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "catalogs": {name: _sha256(path.read_bytes()) for name, path in paths.items()},
        "cells": _count_cells([conv for convs in files.values() for conv in convs]),
        "files": {name: _sha256(content) for name, content in contents.items()},
    }
    args.out.mkdir(parents=True)
    for name, content in contents.items():
        (args.out / name).write_bytes(content)
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    (args.out / "manifest.json").write_text(text, encoding="utf-8")
    print(f"wrote {', '.join(contents)} and manifest.json to {args.out}")


def _to_jsonl(convs: Sequence[Conversation]) -> bytes:
    rows = [json.dumps(conversation_to_dict(conv), ensure_ascii=False) for conv in convs]
    return ("\n".join(rows) + "\n").encode("utf-8")


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _count_cells(convs: Sequence[Conversation]) -> dict[str, dict[str, int]]:
    cells: dict[str, dict[str, int]] = {}
    for conv in convs:
        counts = cells.setdefault(conv.id.rpartition("-")[0], {"conversations": 0, "turns": 0})
        counts["conversations"] += 1
        counts["turns"] += len(conv.turns)
    return cells


def _git_commit() -> str | None:
    """The commit the code is at, marked "-dirty" if files were changed since."""
    command = ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"]
    try:
        result = subprocess.run(
            command, cwd=Path(__file__).parent, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


if __name__ == "__main__":
    main()
