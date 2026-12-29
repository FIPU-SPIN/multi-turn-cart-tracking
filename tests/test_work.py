import json
from dataclasses import replace

import pytest

from sim.catalog import load_catalog
from sim.cells import BASE, CORRECTIONS
from sim.conversation import Spec, conversation_from_dict
from sim.generate import generate_cell
from sim.schema import ops_from_json, ops_to_json
from writer import work
from writer.noise import known_words
from writer.plan import plan_conversation
from writer.prompts import facts, load_cards
from writer.prompts import WORDINGS
from writer.reader import reader_chat
from writer.templates import sentence

CATALOG = load_catalog("data/catalog/train.json")
PRODUCTS = {product.name: product for product in CATALOG}
CARDS = load_cards("train")
SPECS = [Spec(5, "L3", "mixed"), Spec(1, "L1", "explicit"), replace(BASE, ops_per_turn=(2, 3))]
SPECS += [replace(BASE, correction=c) for c in CORRECTIONS]


def fresh(n=2):
    return work.new_rows([c for i, s in enumerate(SPECS) for c in generate_cell(s, CATALOG, n, f"w{i}", f"c{i}")])


def messages(rows):
    return [m for row in rows for m in row["messages"]]


class Writer:
    """Answers with the template sentence, after a number of bad drafts."""

    def __init__(self, rows, bad=0):
        self.answers = {}
        for row in rows:
            for plan in plan_conversation(conversation_from_dict(row["conversation"]), 1):
                self.answers["\n".join(f"- {f}" for f in facts(plan))] = sentence(plan)
        self.bad, self.chats = bad, []

    def __call__(self, chats, seeds):
        self.chats += chats
        self.bad -= 1
        return ["bad" if self.bad >= 0 else self._answer(c[-1]["content"]) for c in chats]

    def _answer(self, content):
        return self.answers[content.split("Facts of the new message:\n")[1].split("\n\nYour last")[0]]


def gold_reader(rows):
    answers = []
    for row in rows:
        conv = conversation_from_dict(row["conversation"])
        answers += [json.dumps(ops_to_json(turn.ops, conv.spec.level)) for turn in conv.turns]
    return lambda chats, seeds: answers


def write(rows, model):
    return work.write_round(rows, model, PRODUCTS, CARDS, 1)


def test_good_drafts_that_the_reader_understands_are_done_after_one_round():
    rows = fresh()
    assert write(rows, Writer(rows)) == len(messages(rows))
    assert work.read_round(rows, gold_reader(rows)) == len(messages(rows))
    assert {work.status(m) for m in messages(rows)} == {"ok"}
    assert not any(work.needs_writer(m) or work.needs_reader(m) for m in messages(rows))


def test_a_rejected_draft_is_written_again_with_the_reasons():
    rows = fresh()[:1]
    model = Writer(rows, bad=1)
    write(rows, model)
    assert rows[0]["messages"][0]["drafts"] == 2
    assert "Your last draft was rejected: bad" in model.chats[1][-1]["content"]


def test_a_writer_that_never_passes_leaves_the_template():
    rows = fresh()
    write(rows, lambda chats, seeds: ["bad"] * len(chats))
    assert {work.status(m) for m in messages(rows)} == {"template"}
    work.read_round(rows, lambda chats, seeds: ["{}"] * len(chats))
    assert not any(work.needs_writer(m) for m in messages(rows))


def test_a_message_only_the_reader_rejects_is_kept_as_disputed_after_three_rewrites():
    rows = fresh()
    for _ in range(4):
        assert write(rows, Writer(rows)) == len(messages(rows))
        work.read_round(rows, lambda chats, seeds: ['{"operations": []}'] * len(chats))
    assert write(rows, Writer(rows)) == 0
    assert {work.status(m) for m in messages(rows)} == {"disputed"}


@pytest.mark.parametrize("answer", ["", "no json", "[]", '{"operations": 3}', '{"operations": [1]}'])
def test_a_broken_answer_of_the_reader_counts_as_disagreement(answer):
    rows = fresh()[:1]
    write(rows, Writer(rows))
    work.read_round(rows, lambda chats, seeds: [answer] * len(chats))
    assert all(m["agreed"] is False for m in messages(rows))


def test_the_reader_may_answer_with_a_bare_list_a_code_block_or_a_singular():
    rows = work.new_rows(generate_cell(Spec(1, "L1", "explicit"), CATALOG, 40, "s", "s"))
    write(rows, Writer(rows))
    ops = [conversation_from_dict(r["conversation"]).turns[0].ops[0] for r in rows]
    answers = [
        "```json\n" + json.dumps([{"action": "add", "product": op.product.removesuffix("s"), "quantity": op.quantity}]) + "\n```"
        for op in ops
    ]
    work.read_round(rows, lambda chats, seeds: answers)
    assert all(m["agreed"] for m in messages(rows))


def test_the_reader_examples_are_correct_and_fit_the_level():
    for level in ("L1", "L2", "L3"):
        chat = reader_chat(level, None, None, (), "Hi")
        examples = list(zip(chat[1:-1:2], chat[2:-1:2]))
        assert len(examples) >= 9
        for _, answer in examples:
            assert ops_from_json(json.loads(answer["content"]), level)
        assert ("unit" in chat[2]["content"]) == (level != "L1")


def test_the_writer_gets_varied_wordings():
    rows = work.new_rows(generate_cell(Spec(1, "L1", "explicit"), CATALOG, 40, "s", "s"))
    seen = []
    write(rows, lambda chats, seeds: [seen.append(c[-1]["content"]) or "bad" for c in chats])
    assert len({w for w in WORDINGS["appended"] for text in seen if f'"{w}"' in text}) >= 5


def test_typographic_marks_are_made_plain():
    rows = work.new_rows(generate_cell(Spec(1, "L1", "explicit"), CATALOG, 5, "s", "s"))
    good = Writer(rows)
    write(rows, lambda chats, seeds: [t.replace(" ", "\u202f") + " Don\u2019t rush." for t in good(chats, seeds)])
    assert all(m["text"].endswith(" Don't rush.") and m["text"].isascii() for m in messages(rows))


def test_the_last_rejected_draft_is_kept_for_reading():
    rows = fresh()[:1]
    write(rows, lambda chats, seeds: ["bad"] * len(chats))
    assert rows[0]["messages"][0]["rejected"] == "bad"


def test_noisy_copies_keep_the_gold_carts_and_the_clean_text():
    rows = fresh()
    write(rows, Writer(rows))
    one = work.noisy_rows(rows, 1, known_words(CATALOG), 1)
    two = work.noisy_rows(rows, 2, known_words(CATALOG), 1)
    for clean, copy in zip(rows, one):
        assert copy["conversation"]["turns"] == clean["conversation"]["turns"]
        assert [m["clean"] for m in copy["messages"]] == [m["text"] for m in clean["messages"]]
        assert copy["conversation"]["source_id"] == clean["conversation"]["id"]
    assert not any(work.needs_writer(m) or work.needs_reader(m) for m in messages(one))
    assert all(work.needs_writer(m) for m in messages(two))
    # The plan is that of the clean conversation, so the clean text still passes.
    echo = lambda chats, seeds: ["Um, " + c[-1]["content"].split("\n")[0].removeprefix("Message: ") for c in chats]
    write(two, echo)
    assert all(m["source"] == "writer" and m["text"].startswith("Um,") for m in messages(two))


def test_rows_survive_saving(tmp_path):
    rows = fresh()
    work.save_rows(tmp_path / "rows.jsonl", rows)
    assert work.load_rows(tmp_path / "rows.jsonl") == json.loads(json.dumps(rows))


def test_training_and_test_cards_differ():
    train, test = load_cards("train"), load_cards("test")
    assert len(train) == len(test) == 12
    for key in ("name", "voice"):
        assert not {c[key] for c in train} & {c[key] for c in test}
    assert not {f for c in train for f in c["forms"]} & {f for c in test for f in c["forms"]}
