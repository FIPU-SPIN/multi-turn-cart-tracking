"""Trains one adapter: python3 -m training.train DATA --model NAME --setup A --out FOLDER

16-bit LoRA: r=32, alpha=64, all attention and MLP layers, 3 epochs,
learning rate 1e-4. One example per message, loss only on the answer. The epoch with the lowest validation loss counts.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ["USE_HUB_KERNELS"] = "NO"
import torch  # noqa: E402
import peft  # noqa: E402
import transformers  # noqa: E402

from evaluation.prompts import SETUPS, VERSION  # noqa: E402
from evaluation.run import MODELS  # noqa: E402
from sim.cli import _git_commit  # noqa: E402
from training.data import batches, examples, padded, parts, rate  # noqa: E402
from writer.benchmark import _hash  # noqa: E402
from writer.run import REVISIONS, model_path  # noqa: E402
from writer.work import load_rows  # noqa: E402

SKIP = ("vision", "visual", "audio", "lm_head", "embed", "projector", "mtp")
WARMUP = 0.03


def main() -> None:
    parser = argparse.ArgumentParser(prog="training.train")
    parser.add_argument("data", type=Path, help="folder with train.jsonl, val.jsonl and manifest.json")
    parser.add_argument("--model", choices=[m for m in MODELS if m != "gemma4-12b"], required=True)
    parser.add_argument("--setup", choices=SETUPS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=32, help="messages per step")
    parser.add_argument("--tokens", type=int, default=8192, help="tokens that go through the model at once")
    parser.add_argument("--checkpointing", action="store_true", help="less memory, slower")
    parser.add_argument("--trial", type=int, help="only this many steps, the longest messages first, nothing is saved")
    args = parser.parse_args()
    if (args.out / "train.json").exists():
        print(f"{args.out} is trained already")
        return
    manifest = json.loads((args.data / "manifest.json").read_text())
    for name, want in manifest["sha256"].items():
        assert _hash(args.data / name) == want, f"{name} was changed"
    name, revision, template = MODELS[args.model]
    REVISIONS[name] = revision
    path = model_path(name)
    tok = transformers.AutoTokenizer.from_pretrained(path)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def encoded(file: str) -> list[tuple[list[int], list[int]]]:
        out = []
        for chat, answer in examples(load_rows(args.data / file), args.setup):
            prompt = tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, return_dict=False, **template)
            out.append((list(prompt), tok(answer, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]))
        return out

    train, val = encoded("train.jsonl"), encoded("val.jsonl")
    lengths, val_lengths = ([len(p) + len(a) for p, a in some] for some in (train, val))
    print(f"{args.model} {args.setup}: {len(train)} training and {len(val)} validation messages, longest {max(lengths)} tokens", flush=True)

    transformers.set_seed(args.seed)
    model = transformers.AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0})
    targets = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and not any(s in n for s in SKIP)]
    model = peft.get_peft_model(model, peft.LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules=targets, task_type="CAUSAL_LM"))
    if args.checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    inner = model.get_base_model()
    params = [p for p in model.parameters() if p.requires_grad]
    assert all(p.dtype == torch.float32 for p in params)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    def loss_sum(some: list[tuple[list[int], list[int]]]) -> torch.Tensor:
        ids, mask, labels = (torch.tensor(x, device=0) for x in padded(some, pad))
        hidden = inner.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        wanted = labels[:, 1:] != -100  # word scores only where an answer token comes next, which saves memory
        logits = inner.lm_head(hidden[:, :-1][wanted]).float()
        return torch.nn.functional.cross_entropy(logits, labels[:, 1:][wanted], reduction="sum")

    @torch.no_grad()
    def validation() -> float:
        model.eval()
        total = sum(loss_sum([val[n] for n in part]).item() for part in parts(range(len(val)), val_lengths, 4 * args.tokens))
        model.train()
        return total / sum(len(a) for _, a in val)

    per_epoch = len(batches(len(train), args.batch, args.seed, 1))
    total = per_epoch * args.epochs
    log = [] if args.trial else [{"epoch": 0, "val_loss": validation()}]
    if log:
        print(f"before training: validation loss {log[0]['val_loss']:.4f}", flush=True)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    step, recent, tokens, started = 0, [], 0, time.time()
    for epoch in range(1, args.epochs + 1):
        plan = batches(len(train), args.batch, args.seed, epoch)
        if args.trial:
            plan = [sorted(range(len(train)), key=lambda n: -lengths[n])[: args.batch], *plan[: args.trial - 1]]
        for batch in plan:
            for group in optimizer.param_groups:
                group["lr"] = args.lr * rate(step, total, WARMUP)
            answers, loss = sum(len(train[n][1]) for n in batch), 0.0
            for part in parts(batch, lengths, args.tokens):
                piece = loss_sum([train[n] for n in part]) / answers
                piece.backward()
                loss += piece.item()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if not torch.isfinite(norm):
                sys.exit(f"the gradient is not finite at step {step}")
            optimizer.step()
            optimizer.zero_grad()
            step += 1
            tokens += sum(lengths[n] for n in batch)
            recent.append(loss)
            if args.trial and step == 1:
                print(f"longest messages: {time.time() - started:.1f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
                started, tokens = time.time(), 0
            if step % 100 == 0:
                mean, used = sum(recent[-100:]) / 100, (time.time() - started) / step
                print(f"step {step}/{total}: loss {mean:.4f}, gradient {norm.item():.2f}, {used:.2f} s per step, "
                      f"{used * (total - step) / 3600:.1f} h left, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
                if step >= 200 and mean > 2 * log[0]["val_loss"]:
                    sys.exit("the training collapsed")
        if args.trial:
            used = time.time() - started
            print(f"TRIAL {args.model} {args.setup} checkpointing={args.checkpointing}: {tokens / used:.0f} tokens/s, peak "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, all 3 epochs {3 * sum(lengths) / tokens * used / 3600:.1f} h, loss {recent}", flush=True)
            return
        log.append({"epoch": epoch, "step": step, "val_loss": validation()})
        model.save_pretrained(args.out / f"epoch{epoch}")
        print(f"epoch {epoch}: validation loss {log[-1]['val_loss']:.5f} after {(time.time() - started) / 60:.0f} min", flush=True)
    best = min(log[1:], key=lambda x: x["val_loss"])["epoch"]
    about = {
        "model": name, "revision": revision, "setup": args.setup, "seed": args.seed, "best_epoch": best, "log": log, "steps": step,
        "lr": args.lr, "warmup": WARMUP, "messages_per_step": args.batch, "tokens_at_once": args.tokens, "checkpointing": args.checkpointing,
        "lora": {"r": 32, "alpha": 64, "dropout": 0.05, "layers": len(targets), "parameters": sum(p.numel() for p in params)},
        "precision": "bf16, adapter in 32 bits", "prompts": VERSION, "examples_in_prompt": False,
        "data": {k: manifest[k] for k in ("version", "sha256")}, "seconds": round(time.time() - started),
        "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1), "gpu": torch.cuda.get_device_name(0), "host": platform.node(),
        "job": os.environ.get("PBS_JOBID"), "git_commit": _git_commit(), "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
    }
    (args.out / "train.json").write_text(json.dumps(about, indent=1) + "\n", encoding="utf-8")
    print(f"best epoch {best}", flush=True)


if __name__ == "__main__":
    main()
