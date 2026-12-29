"""Runs one model on a dataset: python3 -m evaluation.run DATA --model NAME --out FOLDER

Every setup and mode gets its own file. Files that are there already are kept, so a stopped job goes on.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from evaluation import score
from evaluation.prompts import SETUPS, VERSION, system
from evaluation.runner import Answer, Model, run_setup
from sim.cli import _git_commit
from sim.schema import LEVELS
from writer.benchmark import _hash
from writer.work import load_rows, save_rows

MODES = ("free", "gold")
# Short name: Hugging Face name, pinned version, settings of its chat template
MODELS = {
    "qwen3.5-0.8b": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17", {"enable_thinking": False}),
    "qwen3.5-2b": ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc", {"enable_thinking": False}),
    "qwen3.5-4b": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", {"enable_thinking": False}),
    "qwen3.5-9b": ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a", {"enable_thinking": False}),
    "llama3.2-3b": (
        "meta-llama/Llama-3.2-3B-Instruct", "0cb88a4f764b7a12671c53f0838cd831a0843b95", {"date_string": "26 Jul 2024"},
    ),
    "llama3.1-8b": (
        "meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659", {"date_string": "26 Jul 2024"},
    ),
    "gemma4-12b": ("google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d", {"enable_thinking": False}),
}
CONTEXT, MAX_TOKENS = 16384, 1536


def main() -> None:
    parser = argparse.ArgumentParser(prog="evaluation.run")
    parser.add_argument("data", type=Path)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gold-cells", default="", help="start of the ids that also run from correct history")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--trained", type=Path, help="folder with the merged weights of a model trained for --setup")
    parser.add_argument("--setup", choices=SETUPS)
    parser.add_argument("--adapter", type=Path, help="where the merged weights came from, for the record")
    args = parser.parse_args()
    if args.trained and not (args.setup and args.adapter):
        parser.error("--trained needs --setup and --adapter")
    benchmark = benchmark_of(args.data)
    rows = load_rows(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    setups = [args.setup] if args.setup else SETUPS
    todo = [(s, m) for s in setups for m in args.modes if not _file(args, s, m).exists()]
    if not todo:
        print("everything is there already")
        return
    shown = args.trained is None
    model, about = load_model(args.model, args.trained)
    about |= facts(args.data, benchmark, setups, shown) | {"gold_cells": args.gold_cells}
    if args.trained:
        about["adapter"] = {"folder": str(args.adapter), "training": json.loads((args.adapter.parent / "train.json").read_text())}
    about_file(args.out, args.model, args.setup if args.trained else None).write_text(json.dumps(about, indent=1) + "\n", encoding="utf-8")
    for setup, mode in todo:
        started = time.time()
        results = run_setup(rows_for(rows, mode, args.gold_cells), setup, mode, model, shown)
        save_rows(_file(args, setup, mode), results)
        found = score.summary(score.turns(rows, results))
        print(f"{args.model} {setup} {mode}: {time.time() - started:.0f} s, {found}", flush=True)


def facts(data: Path, benchmark: dict | None, setups: Sequence[str], shown: bool) -> dict:
    """What every description file says about a run."""
    return {
        "data": str(data), "benchmark": benchmark, "prompts": VERSION, "examples_in_prompt": shown, "git_commit": _git_commit(),
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "host": platform.node(),
        "system_prompts": {f"{s}-{l}": system(s, l, shown) for s in setups for l in LEVELS},
    }


def about_file(out: Path, model: str, setup: str | None) -> Path:
    """Trained models are a different model in every setup."""
    return out / (f"{model}-{setup}.json" if setup else f"{model}.json")


def rows_for(rows: list[dict], mode: str, gold_cells: str) -> list[dict]:
    return [r for r in rows if mode == "free" or r["conversation"]["id"].startswith(gold_cells)]


def benchmark_of(data: Path) -> dict | None:
    """Version and hash of a frozen benchmark, or of the validation set. Stops if the file was changed."""
    path = data.with_name("manifest.json")
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if "sha256" not in manifest:
        return None
    want = manifest["sha256"] if isinstance(manifest["sha256"], str) else manifest["sha256"][data.name]
    if _hash(data) != want:
        raise SystemExit(f"{data} is not the file that was frozen")
    return {"version": manifest["version"], "sha256": want}


def _file(args: argparse.Namespace, setup: str, mode: str) -> Path:
    return args.out / f"{args.model}-{setup}-{mode}.jsonl"


def load_model(short: str, trained: Path | None = None) -> tuple[Model, dict]:
    import torch
    import transformers
    import vllm

    from writer.run import REVISIONS, model_path

    name, revision, template = MODELS[short]
    REVISIONS[name] = revision
    path = str(trained) if trained else model_path(name)
    tokenizer = transformers.AutoTokenizer.from_pretrained(path)
    sees = "vision_config" in json.loads((Path(path) / "config.json").read_text())
    extra = {"limit_mm_per_prompt": {"image": 0, "video": 0, "audio": 0}} if sees else {}
    llm = vllm.LLM(
        path, dtype="bfloat16", max_model_len=CONTEXT, max_num_seqs=64, gpu_memory_utilization=0.92, seed=0, **extra
    )
    greedy = vllm.SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS)

    def answer(chats: list[list[dict]]) -> list[Answer]:
        prompts = [
            list(tokenizer.apply_chat_template(c, tokenize=True, add_generation_prompt=True, return_dict=False, **template))
            for c in chats
        ]
        fits = [n for n, ids in enumerate(prompts) if len(ids) + MAX_TOKENS <= CONTEXT]
        answers = [Answer("", len(ids), 0, "too long") for ids in prompts]
        for n, out in zip(fits, llm.generate([{"prompt_token_ids": prompts[n]} for n in fits], greedy, use_tqdm=False)):
            got = out.outputs[0]
            answers[n] = Answer(got.text, len(prompts[n]), len(got.token_ids), got.finish_reason, out.num_cached_tokens)
        return answers

    about = {
        "model": name, "revision": revision, "chat_template": template, "max_tokens": MAX_TOKENS, "context": CONTEXT,
        "versions": {"vllm": vllm.__version__, "transformers": transformers.__version__, "torch": torch.__version__},
        "gpu": torch.cuda.get_device_name(0),
    }
    return answer, about


if __name__ == "__main__":
    main()
