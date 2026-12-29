"""The rounds of writing and checking. The models are passed in, so this runs without a GPU.

A row is {"conversation": ..., "messages": [...]}, with one message per turn:
text, source ("writer", "bank", "template" or "rule"), agreed (the second model's verdict, None if it
has not read the text), answer (what it understood), rounds, drafts, and clean for noisy copies.
"""
from __future__ import annotations

import json
import os
import random
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from sim.catalog import Product
from sim.conversation import Conversation, conversation_from_dict, conversation_to_dict
from writer.noise import lexical
from writer.plan import Plan, plan_conversation
from writer.prompts import noise_chat, pick_style, writer_chat
from writer.reader import agrees, reader_chat
from writer.rules import check
from writer.templates import sentence

MAX_DRAFTS = 4  # per round, to pass the rule checker
MAX_ROUNDS = 4  # the first text and three rewrites

# Takes chats and seeds, returns one text per chat.
Model = Callable[[list[list[dict]], list[int]], list[str]]


def new_rows(convs: Sequence[Conversation]) -> list[dict]:
    return [
        {"conversation": conversation_to_dict(conv), "messages": [_blank() for _ in conv.turns]}
        for conv in convs
    ]


def _blank(clean: str | None = None) -> dict:
    return {
        "text": None, "source": None, "agreed": None, "answer": None,
        "rounds": 0, "drafts": 0, "clean": clean,
    }


def noisy_rows(rows: Sequence[dict], tier: int, known: frozenset[str], seed: int) -> list[dict]:
    """Noisy copies of finished conversations. Tier 1 is done at once, tier 2 needs the writer."""
    copies = []
    for row in rows:
        conv = dict(row["conversation"])
        source = conv["id"]
        conv.update(id=f"{source}-noise{tier}", source_id=source, noise_tier=tier)
        messages = [_blank(clean=message["text"]) for message in row["messages"]]
        if tier == 1:
            rng = random.Random(f"{seed}:{source}")
            for message in messages:
                message.update(text=lexical(message["clean"], known, rng), source="rule")
        copies.append({"conversation": conv, "messages": messages})
    return copies


_MARKS = str.maketrans(
    {"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2010": "-", "\u2011": "-"}
)


def plain(text: str) -> str:
    """One line with ordinary quotes, hyphens and spaces, as people type them."""
    return " ".join(text.translate(_MARKS).split()).strip('" ')


def needs_writer(message: dict) -> bool:
    if message["text"] is None:
        return True
    again = message["agreed"] is False and message["source"] == "writer"
    return again and message["rounds"] < MAX_ROUNDS


def needs_reader(message: dict) -> bool:
    return message["text"] is not None and message["agreed"] is None and message["source"] != "rule"


def status(message: dict) -> str:
    if message["source"] in ("writer", "bank") and message["agreed"] is False:
        return "disputed"
    return {"writer": "ok", "bank": "ok"}.get(message["source"], message["source"])


def write_round(
    rows: list[dict], model: Model, products: Mapping[str, Product], cards: list[dict], seed: int
) -> int:
    """Write every open message. New ones go turn by turn, since each sees the earlier ones."""
    plans = [plan_conversation(_conv(row), seed) for row in rows]
    todo = [
        (r, t) for r, row in enumerate(rows) for t, m in enumerate(row["messages"]) if needs_writer(m)
    ]
    for turn in sorted({t for _, t in todo}):
        _write([job for job in todo if job[1] == turn], rows, plans, model, products, cards, seed)
    return len(todo)


def _conv(row: dict) -> Conversation:
    return conversation_from_dict(row["conversation"])


def _write(jobs, rows, plans, model, products, cards, seed) -> None:
    rejected: dict[tuple[int, int], tuple[str | None, list[str]]] = {}
    for r, t in jobs:
        message = rows[r]["messages"][t]
        message["rounds"] += 1
        hint = f"A careful reader misunderstood it as: {message['answer']}. Make it clearer."
        rejected[r, t] = (message["text"], [hint] if message["text"] else [])
    for draft in range(MAX_DRAFTS):
        chats, seeds = [], []
        for r, t in jobs:
            message = rows[r]["messages"][t]
            chats.append(_chat(rows[r], t, plans[r][t], cards, *rejected[r, t]))
            seeds.append(random.Random(f"{seed}:{r}:{t}:{message['drafts']}").getrandbits(31))
            message["drafts"] += 1
        left = []
        for (r, t), text in zip(jobs, model(chats, seeds), strict=True):
            text = plain(text)
            problems = check(plans[r][t], text, products)
            if problems:
                rejected[r, t] = (text, problems)
                rows[r]["messages"][t]["rejected"] = text
                left.append((r, t))
            else:
                rows[r]["messages"][t].update(text=text, source="writer", agreed=None, answer=None)
        jobs = left
        if not jobs:
            return
    for r, t in jobs:
        message = rows[r]["messages"][t]
        message["problems"] = rejected[r, t][1]
        if message["text"] is None:  # otherwise the earlier text stays, as disputed
            text = message["clean"] or sentence(plans[r][t])
            message.update(text=text, source="template")


def _chat(row: dict, t: int, plan: Plan, cards, rejected: str | None, problems: list[str]) -> list[dict]:
    message = row["messages"][t]
    if message["clean"] is not None:
        return noise_chat(plan, message["clean"], rejected, problems)
    conv_id = row["conversation"]["id"]
    card, form = pick_style(cards, plan, conv_id, t)
    earlier = [m["text"] for m in row["messages"][:t]]
    return writer_chat(plan, card, form, earlier, rejected, problems)


def read_round(rows: list[dict], model: Model) -> int:
    """Let the second model read every message that it has not read yet."""
    jobs, chats = [], []
    for row in rows:
        conv = _conv(row)
        carts = [(), *(turn.cart for turn in conv.turns)]
        for t, message in enumerate(row["messages"]):
            if needs_reader(message):
                before = carts[t - 1] if t else None
                previous = row["messages"][t - 1]["text"] if t else None
                chats.append(reader_chat(conv.spec.level, before, previous, carts[t], message["text"]))
                jobs.append((message, conv.spec.level, carts[: t + 1], carts[t + 1]))
    for (message, level, carts, gold), answer in zip(jobs, model(chats, [0] * len(chats)), strict=True):
        message["answer"] = " ".join(answer.split())
        message["agreed"] = agrees(answer, level, carts, gold)
    return len(jobs)


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def save_rows(path: Path, rows: Sequence[dict]) -> None:
    """Replace the file in one step, so that a killed job never leaves half a file."""
    temporary = path.with_suffix(".tmp")
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)
