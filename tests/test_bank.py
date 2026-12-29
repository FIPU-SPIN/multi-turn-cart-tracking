"""Sentences written in advance, filled in by a script."""
import random
import re
from collections import Counter
from dataclasses import replace

import pytest

from sim.catalog import load_catalog
from sim.cells import BASE, CORRECTIONS
from sim.conversation import Spec, conversation_from_dict
from sim.generate import generate_cell
from writer import work
from writer.bank import _Words, fill, fill_spoken, load_bank
from writer.plan import plan_conversation
from writer.rules import check

CATALOG = load_catalog("data/catalog/train.json")
PRODUCTS = {product.name: product for product in CATALOG}
BANK = load_bank("train")
SPECS = [Spec(10, "L3", "mixed"), Spec(10, "L2", "mixed"), Spec(10, "L1", "explicit"), Spec(1, "L3", "explicit")]
SPECS += [replace(BASE, ops_per_turn=(2, 3)), replace(BASE, ops_per_turn=(4, 5))]
SPECS += [replace(BASE, correction=c) for c in CORRECTIONS]
SEED = 5


@pytest.fixture(scope="module")
def rows():
    rows = work.new_rows(
        [c for i, s in enumerate(SPECS) for c in generate_cell(s, CATALOG, 25, f"b{i}", f"c{i}")]
    )
    fill(rows, BANK, PRODUCTS, SEED)
    return rows


def turns(rows):
    for row in rows:
        plans = plan_conversation(conversation_from_dict(row["conversation"]), SEED)
        yield from zip(plans, row["messages"], strict=True)


def test_every_message_says_what_its_plan_says(rows):
    broken = [(m["text"], check(p, m["text"], PRODUCTS)) for p, m in turns(rows)]
    assert [b for b in broken if b[1]] == []


def test_the_bank_always_has_a_sentence(rows):
    assert Counter(m["source"] for _, m in turns(rows)) == {"bank": sum(len(r["messages"]) for r in rows)}
    assert {work.status(m) for _, m in turns(rows)} == {"ok"}


def test_no_model_writes_these_messages_again(rows):
    assert not any(work.needs_writer(m) for _, m in turns(rows))


def test_the_same_seed_gives_the_same_messages(rows):
    again = work.new_rows([conversation_from_dict(r["conversation"]) for r in rows[:30]])
    fill(again, BANK, PRODUCTS, SEED)
    assert [m["text"] for r in again for m in r["messages"]] == [m["text"] for r in rows[:30] for m in r["messages"]]


def test_the_new_brand_never_stands_next_to_the_old_one(rows):
    seen = 0
    for plan, message in turns(rows):
        for part in plan.parts:
            if part.ref.kind == "same_but" and part.changes != "product":
                old = getattr(part.ref.base.attributes, part.changes)
                new = getattr(part.op.attributes, part.changes)
                text = message["text"].lower()
                seen += 1
                assert f"{old} {new}" not in text and f"{new} {old}" not in text
                if part.base_named:
                    assert re.search(r"\b(but|only|amount)\b", text.split(new)[0]), text
    assert seen > 20


KINDS = [k for k, v in BANK.items() if isinstance(v, dict) and k != "spoken"]


@pytest.fixture(scope="module")
def plans():
    """Up to 40 plans of every kind."""
    found = {kind: [] for kind in KINDS}
    for i, spec in enumerate(SPECS):
        for conv in generate_cell(spec, CATALOG, 120, f"p{i}", f"p{i}"):
            for plan, before in zip(plan_conversation(conv, SEED), (None, *conv.turns)):
                if plan.where:
                    kind = "slip" if plan.where == "same" else "mistake"
                elif plan.parts[0].effect == "undone" and len(before.ops) > 1:
                    kind = "undone_all"
                elif len(plan.parts) == 1:
                    kind = _Words._kind(plan.parts[0])
                else:
                    continue
                found[kind].append(plan)
    return {kind: random.Random(1).sample(some, min(40, len(some))) for kind, some in found.items()}


@pytest.mark.parametrize("kind", KINDS)
def test_every_sentence_of_the_bank_can_be_used(kind, plans):
    useless = []
    for form, sentences in BANK[kind].items():
        for sentence in sentences:
            bank = {**BANK, kind: {**BANK[kind], form: [sentence]}}
            if not any(usable(bank, (kind, sentence), plan) for plan in plans[kind]):
                useless.append(sentence)
    assert useless == []


def usable(bank, wanted, plan):
    for k in range(8):
        rng = random.Random(k)
        words = _Words(bank, rng, Counter(), several=wanted[0] == "undone_all")
        text = words.message(plan, rng.choice(bank["voices"]))
        if text and wanted in words.chosen and not check(plan, text, PRODUCTS):
            return True
    return False


def test_spoken_noise_is_varied_and_keeps_the_meaning(rows):
    copies = work.noisy_rows(rows[25:50] + rows[100:125], 2, frozenset(), SEED)
    fill_spoken(copies, BANK, PRODUCTS, SEED)
    texts = []
    for plan, message in turns(copies):
        texts.append(message["text"])
        assert check(plan, message["text"], PRODUCTS) == []
        assert message["text"] != message["clean"]
    first = Counter(re.split(r"[\s,]+", t.lower())[0] for t in texts)
    assert first.most_common(1)[0][1] < 0.2 * len(texts)


def test_messages_start_with_a_capital_unless_the_voice_is_typed(rows):
    lower = {v["name"] for v in BANK["voices"] if v.get("lower")}
    for row in rows:
        for message in row["messages"]:
            text = message["text"]
            if message["voice"] in lower:
                assert text == text.lower()
            else:
                assert not text[0].isalpha() or text[0].isupper()


def test_no_double_question_marks_and_the_cart_is_named_once_per_request(rows):
    for plan, message in turns(rows):
        text = message["text"]
        assert not re.search(r"[?!.]{2}", text), text
        if len(plan.parts) == 1 and not plan.where:
            assert len(re.findall(r"\bcart\b", text)) < 2, text


@pytest.mark.parametrize("name", ("train", "test"))
def test_undo_after_several_operations_says_that_it_means_all_of_them(name):
    """After four requests, "undo the last change" could mean the last one only."""
    bank = load_bank(name)
    every = {fragment for form in bank["undone_all"].values() for fragment in form}
    rows = work.new_rows(generate_cell(replace(BASE, ops_per_turn=(2, 3)), CATALOG, 120, "undo", "undo"))
    used = Counter()
    fill(rows, bank, PRODUCTS, SEED, used)
    undos = sum(
        op["action"] == "undo" for row in rows for turn in row["conversation"]["turns"] for op in turn["ops"]
    )
    assert undos > 20
    assert sum(n for (kind, text), n in used.items() if kind == "undone_all" and text in every) == undos
    assert not any(kind == "undone" for kind, _ in used)
