"""The training data and the examples made from it. The training itself needs a GPU and is checked in its job."""
import json
import random
import re

import pytest

from evaluation import prompts
from evaluation.runner import Answer, run_setup
from sim.cart import apply_turn, same_cart
from sim.catalog import load_catalog
from writer import work

SETUPS = prompts.SETUPS


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from writer import training

    out = tmp_path_factory.mktemp("t") / "training-0.1"
    training.build(out, "0.1", 5, sizes=(60, 20), processes=4)
    return out


@pytest.fixture(scope="module")
def rows(built):
    return work.load_rows(built / "train.jsonl")


def test_both_sets_are_complete_and_have_all_three_noise_tiers(built, rows):
    val = work.load_rows(built / "val.jsonl")
    assert [r["conversation"]["id"] for r in rows] == [f"train-{n:04d}" for n in range(1, 61)]
    assert [r["conversation"]["id"] for r in val] == [f"val-{n:04d}" for n in range(1, 21)]
    assert {r["conversation"]["noise_tier"] for r in rows} == {0, 1, 2}
    for row in rows + val:
        assert len(row["messages"]) == len(row["conversation"]["turns"]) and all(m["text"] for m in row["messages"])
        for m in row["messages"]:
            assert (m["clean"] is None) == (row["conversation"]["noise_tier"] == 0)
            assert row["conversation"]["noise_tier"] != 1 or m["text"] == m["text"].lower()


def test_only_training_products_and_training_sentences_are_used(built, rows):
    manifest = json.loads((built / "manifest.json").read_text())
    assert manifest["sentences"] == "data/sentences/train.json" and set(manifest["sha256"]) == {"train.jsonl", "val.jsonl"}
    names = {p.name for p in load_catalog("data/catalog/train.json")}
    used = {line["product"] for r in rows for t in r["conversation"]["turns"] for line in t["cart"]}
    assert used and used <= names


def test_undoing_several_requests_says_that_all_of_them_are_undone(rows):
    from writer.bank import load_bank

    both = load_bank("train")["undone_all"]
    assert len(both["do"]) >= 10 and len(both["say"]) >= 10
    assert not {s for f in both.values() for s in f} & {s for f in load_bank("test")["undone_all"].values() for s in f}


def test_building_again_gives_the_same_files(built, tmp_path):
    from writer import training

    training.build(tmp_path / "again", "0.1", 5, sizes=(60, 20), processes=2)
    for name in ("train.jsonl", "val.jsonl"):
        assert (tmp_path / "again" / name).read_bytes() == (built / name).read_bytes()


@pytest.mark.parametrize("setup", SETUPS)
def test_trained_models_get_the_same_rules_without_the_examples(setup):
    for level in ("L1", "L2", "L3"):
        short, full = prompts.system(setup, level, shown=False), prompts.system(setup, level)
        assert full.startswith(short) and "Example" not in short
        assert prompts.opening(setup, level, shown=False) == [{"role": "system", "content": short}]
        assert prompts.examples(level)[0][0][0] not in short


@pytest.mark.parametrize("setup", SETUPS)
def test_a_training_example_is_what_the_model_sees_in_the_evaluation(rows, setup):
    """One example per message: the evaluation's input from correct history, and the correct answer."""
    from training.data import examples

    seen = []

    def model(chats):
        seen.extend(json.dumps(c) for c in chats)
        return [Answer("", 1, 1, "stop")] * len(chats)

    run_setup(rows, setup, "gold", model, shown=False)
    made = examples(rows, setup)
    assert sorted(json.dumps(chat) for chat, _ in made) == sorted(seen)
    assert len(made) == sum(len(r["messages"]) for r in rows)


@pytest.mark.parametrize("setup", SETUPS)
def test_the_answers_of_the_training_examples_give_the_correct_carts(rows, setup):
    from evaluation.runner import read_answer
    from training.data import examples

    answers = iter(examples(rows, setup))
    for row in rows:
        conv = work._conv(row)
        carts = [()]
        for turn in conv.turns:
            got = read_answer(next(answers)[1], setup, conv.spec.level)
            assert got is not None
            cart = got if setup == "A" else apply_turn(carts, got).cart
            assert same_cart(cart, turn.cart)
            carts.append(turn.cart)


def test_an_epoch_uses_every_example_once_and_parts_stay_small():
    from training.data import batches, parts

    lengths = [random.Random(n).randint(10, 900) for n in range(203)]
    epoch = batches(len(lengths), 32, seed=42, epoch=1)
    assert sorted(n for b in epoch for n in b) == list(range(203)) and [len(b) for b in epoch] == [32] * 6 + [11]
    assert epoch != batches(len(lengths), 32, seed=42, epoch=2) and epoch == batches(len(lengths), 32, seed=42, epoch=1)
    for batch in epoch:
        split = parts(batch, lengths, 2000)
        assert sorted(n for p in split for n in p) == sorted(batch)
        assert all(len(p) * max(lengths[n] for n in p) <= 2000 for p in split)
    assert parts([0], [5000], 2000) == [[0]]  # too long for the limit: alone, never dropped


def test_results_of_trained_models_get_their_own_description(tmp_path):
    from evaluation.run import about_file

    assert about_file(tmp_path, "qwen3.5-2b", None).name == "qwen3.5-2b.json"
    assert about_file(tmp_path, "qwen3.5-2b", "B").name == "qwen3.5-2b-B.json"


def test_only_the_answer_counts_for_the_loss():
    from training.data import padded

    ids, mask, labels = padded([([5, 6, 7], [8, 9]), ([1], [2])], pad=0)
    assert ids == [[5, 6, 7, 8, 9], [1, 2, 0, 0, 0]] and mask == [[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]]
    assert labels == [[-100, -100, -100, 8, 9], [-100, 2, -100, -100, -100]]


def test_the_learning_rate_warms_up_and_then_falls_to_zero():
    from training.data import rate

    values = [rate(step, 100, 0.03) for step in range(100)]
    assert values[0] == pytest.approx(1 / 3) and max(values) == values[2] == 1.0
    assert values[3:] == sorted(values[3:], reverse=True) and 0 < values[-1] < 0.02


def test_adapter_layers_find_their_place_in_the_model_files():
    from training.merge import places

    adapter = [f"base_model.model.model.layers.0.mlp.up_proj.lora_{x}.weight" for x in "AB"]
    assert places(adapter, {"model.layers.0.mlp.up_proj.weight"}) == {"model.layers.0.mlp.up_proj.weight": tuple(adapter)}
    inside = "model.language_model.layers.0.mlp.up_proj.weight"  # Qwen3.5 files also hold the image part
    assert places(adapter, {inside}) == {inside: tuple(adapter)}
    with pytest.raises(ValueError):
        places(adapter, {"model.layers.1.mlp.up_proj.weight"})


def test_a_changed_training_file_is_noticed(built, tmp_path):
    from evaluation.run import benchmark_of

    assert benchmark_of(built / "val.jsonl")["version"] == "0.1"
    (tmp_path / "manifest.json").write_text((built / "manifest.json").read_text())
    (tmp_path / "val.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit):
        benchmark_of(tmp_path / "val.jsonl")
