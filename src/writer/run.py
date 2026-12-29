"""Command line for the writing jobs: python3 -m writer.run new|noise|write|read ...

write and read load a model and need envs/serve and a GPU. The others need neither.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from sim.catalog import load_catalog
from sim.cells import PILOT_CELLS, TEST_CELLS, Cell, build_cells
from sim.cli import _git_commit
from writer import bank, work
from writer.noise import known_words
from writer.prompts import ROOT, VERSION, load_cards

# Local writing models, not used for the published data. The small one runs on one GPU.
WRITERS = {"large": "openai/gpt-oss-120b", "small": "openai/gpt-oss-20b"}
BANK_WRITER = "a large language model, sentences written in advance"
READER = "mistralai/Ministral-3-14B-Instruct-2512-BF16"
REVISIONS = {
    WRITERS["large"]: "b5c939de8f754692c1647ca79fbf85e8c1e70f8a",
    WRITERS["small"]: "6cee5e81ee83917806bbde320786a8fb61efebee",
    READER: "e4cc03482199411cf0051723b3303e2c6a93c8b6",
}


def trial_cells() -> tuple[Cell, ...]:
    """A few conversations of every type of the test set, with training products."""
    special = [c for c in TEST_CELLS if c.name.startswith(("corr-", "ops-"))]
    cells = [replace(c, name=f"trial-{c.name}", n=5, products="train") for c in special]
    return (*cells, *(replace(c, name=f"trial-{c.name}", n=3) for c in PILOT_CELLS))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="writer.run")
    commands = parser.add_subparsers(dest="command", required=True)
    new = commands.add_parser("new", help="simulate conversations and start their file")
    new.add_argument("--split", choices=("pilot", "trial"), required=True)
    new.add_argument("--seed", type=int, required=True)
    new.add_argument("--writer", choices=(*WRITERS, "bank"), default="large", help="bank: sentences written in advance, no model")
    new.add_argument("--out", type=Path, required=True, help="a new folder")
    noise = commands.add_parser("noise", help="make noisy copies of finished conversations")
    noise.add_argument("file", type=Path)
    noise.add_argument("--tier", type=int, choices=(1, 2), required=True)
    noise.add_argument("--cell", required=True, help="start of the conversation ids to copy")
    noise.add_argument("--seed", type=int, required=True)
    for name in ("write", "read"):
        command = commands.add_parser(name, help="one round with a model")
        command.add_argument("file", type=Path)
        command.add_argument("--seed", type=int, required=True)
        command.add_argument("--gpus", type=int, default=2 if name == "write" else 1)
        command.add_argument("--writer", choices=WRITERS, default="large")
    args = parser.parse_args(argv)
    {"new": _new, "noise": _noise, "write": _write, "read": _read}[args.command](args)


def _catalogs():
    return [load_catalog(ROOT / f"data/catalog/{name}.json") for name in ("train", "heldout")]


def _train_products():
    return {product.name: product for product in _catalogs()[0]}


def _new(args: argparse.Namespace) -> None:
    if args.out.exists():
        raise SystemExit(f"{args.out} already exists, choose a new folder")
    cells = PILOT_CELLS if args.split == "pilot" else trial_cells()
    rows = work.new_rows(build_cells(cells, *_catalogs(), args.seed))
    if args.writer == "bank":
        bank.fill(rows, bank.load_bank("train"), _train_products(), args.seed)
    args.out.mkdir(parents=True)
    work.save_rows(args.out / "clean.jsonl", rows)
    manifest = {
        "split": args.split, "seed": args.seed, "git_commit": _git_commit(),
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if args.writer == "bank":
        manifest |= {"writer": BANK_WRITER, "sentences": "data/sentences/train.json"}
    else:
        writer = WRITERS[args.writer]
        manifest |= {
            "writer": writer, "reader": READER,
            "revisions": {name: REVISIONS[name] for name in (writer, READER)},
            "prompts": VERSION, "style_cards": "train",
        }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} conversations, {sum(len(r['messages']) for r in rows)} messages")


def _noise(args: argparse.Namespace) -> None:
    target = args.file.with_name(f"noise{args.tier}.jsonl")
    if target.exists():
        print(f"{target} is already there, nothing to do")
        return
    rows = [r for r in work.load_rows(args.file) if r["conversation"]["id"].startswith(args.cell)]
    if not rows:
        raise SystemExit(f"no conversation id starts with {args.cell}")
    known = known_words([product for catalog in _catalogs() for product in catalog])
    copies = work.noisy_rows(rows, args.tier, known, args.seed)
    if args.tier == 2 and rows[0]["messages"][0]["source"] == "bank":
        bank.fill_spoken(copies, bank.load_bank("train"), _train_products(), args.seed)
    work.save_rows(target, copies)


def _write(args: argparse.Namespace) -> None:
    rows = work.load_rows(args.file)
    if not any(work.needs_writer(m) for r in rows for m in r["messages"]):
        print("nothing to write")
        return
    model = load_model(WRITERS[args.writer], args.gpus, temperature=1.0, max_tokens=3000)
    started = time.time()
    count = work.write_round(rows, model, _train_products(), load_cards("train"), args.seed)
    work.save_rows(args.file, rows)
    _print_state(rows, f"wrote {count} messages in {time.time() - started:.0f} s")


def _read(args: argparse.Namespace) -> None:
    rows = work.load_rows(args.file)
    if not any(work.needs_reader(m) for r in rows for m in r["messages"]):
        print("nothing to read")
        return
    model = load_model(READER, args.gpus, temperature=0.0, max_tokens=700)
    started = time.time()
    count = work.read_round(rows, model)
    work.save_rows(args.file, rows)
    _print_state(rows, f"read {count} messages in {time.time() - started:.0f} s")


def _print_state(rows: list[dict], what: str) -> None:
    counts = Counter(work.status(m) for r in rows for m in r["messages"])
    print(f"{what}; now {dict(counts)}", flush=True)


def final_answer(raw: str) -> str:
    """gpt-oss thinks first; its answer is the "final" channel. Other models only answer."""
    if "<|channel|>" in raw:
        parts = raw.rsplit("<|channel|>final<|message|>", 1)
        raw = parts[1] if len(parts) == 2 else ""
    return re.split(r"<\|(?:return|end|start|call)\|>|</s>", raw)[0].strip()


def model_path(name: str) -> str:
    """The pinned version in the Hugging Face cache."""
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    path = home / "hub" / ("models--" + name.replace("/", "--")) / "snapshots" / REVISIONS[name]
    if not (path / "config.json").exists():
        raise SystemExit(f"{name} is not in the cache: {path}")
    return str(path)


def load_model(name: str, gpus: int, temperature: float, max_tokens: int) -> work.Model:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    path = model_path(name)
    tokenizer = AutoTokenizer.from_pretrained(path)
    thinking = {"reasoning_effort": "medium"} if name in WRITERS.values() else {}
    extra = {"limit_mm_per_prompt": {"image": 0}} if name == READER else {}
    llm = LLM(
        path, tensor_parallel_size=gpus, max_model_len=6144, max_num_seqs=128,
        gpu_memory_utilization=0.92, seed=0, **extra,
    )

    def generate(chats: list[list[dict]], seeds: list[int]) -> list[str]:
        prompts = []
        for chat in chats:
            ids = tokenizer.apply_chat_template(
                chat, tokenize=True, add_generation_prompt=True, return_dict=False, **thinking
            )
            prompts.append({"prompt_token_ids": list(ids)})
        settings = [
            SamplingParams(
                temperature=temperature, max_tokens=max_tokens, seed=seed, skip_special_tokens=False
            )
            for seed in seeds
        ]
        return [final_answer(out.outputs[0].text) for out in llm.generate(prompts, settings)]

    return generate


if __name__ == "__main__":
    main()
