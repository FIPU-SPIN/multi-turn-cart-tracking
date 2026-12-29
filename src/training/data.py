"""Training examples: one per message, with exactly the input of the evaluation and the correct answer."""
from __future__ import annotations

import math
import random
from collections.abc import Sequence

from evaluation.runner import Answer, Talk

NOTHING = Answer("", 0, 0, "stop")


def examples(rows: Sequence[dict], setup: str) -> list[tuple[list[dict], str]]:
    """(messages, answer), with correct earlier answers and without the example conversations."""
    out = []
    for row in rows:
        talk = Talk(row, setup, "gold", shown=False)
        for t in range(len(talk.conv.turns)):
            chat = talk.chat(t)
            talk.take(t, NOTHING)  # in this mode the correct answer becomes the earlier one
            out.append((chat, talk.answers[-1]))
    return out


def batches(n: int, size: int, seed: int, epoch: int) -> list[list[int]]:
    """One epoch in random order."""
    order = list(range(n))
    random.Random(f"{seed}:{epoch}").shuffle(order)
    return [order[i : i + size] for i in range(0, n, size)]


def parts(batch: Sequence[int], lengths: Sequence[int], limit: int) -> list[list[int]]:
    """Split a batch so that every part fits into the memory: at most limit tokens with padding."""
    out: list[list[int]] = []
    for n in sorted(batch, key=lambda n: lengths[n]):
        if out and (len(out[-1]) + 1) * lengths[n] <= limit:
            out[-1].append(n)
        else:
            out.append([n])
    return out


def padded(examples: Sequence[tuple[list[int], list[int]]], pad: int) -> tuple[list, list, list]:
    """(prompt, answer) token lists as one block: ids, mask and labels.
    Only answer tokens have a label."""
    longest = max(len(p) + len(a) for p, a in examples)
    fill = [longest - len(p) - len(a) for p, a in examples]
    ids = [p + a + [pad] * f for (p, a), f in zip(examples, fill)]
    mask = [[1] * (longest - f) + [0] * f for f in fill]
    labels = [[-100] * len(p) + a + [-100] * f for (p, a), f in zip(examples, fill)]
    return ids, mask, labels


def rate(step: int, total: int, warmup: float) -> float:
    """Share of the learning rate at a step (from 0): up during the warmup, then down in a line."""
    up = max(1, math.ceil(warmup * total))
    return (step + 1) / up if step < up else (total - step) / (total - up + 1)
