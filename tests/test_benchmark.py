"""The frozen benchmark: how it is built, and that nobody changes it afterwards."""
import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from sim.cells import TEST_CELLS
from writer import benchmark
from writer.bank import load_bank
from writer.work import load_rows

FROZEN = sorted(Path("data").glob("benchmark-*"))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("b") / "benchmark-0.1"
    benchmark.build(out, "0.1", 7, tuple(replace(c, n=3) for c in TEST_CELLS), processes=4)
    return out


def _sentences(bank):
    for kind, forms in bank.items():
        if kind in ("about", "voices", "spoken"):
            continue
        for group in forms.values() if isinstance(forms, dict) else [forms]:
            yield from (re.sub(r"[^\w{} ]", "", s.lower()).strip() for s in group)


def test_the_test_sentences_are_not_in_the_training_sentences():
    train, test = list(_sentences(load_bank("train"))), list(_sentences(load_bank("test")))
    assert not set(train) & set(test)
    assert not {v["name"] for v in load_bank("train")["voices"]} & {v["name"] for v in load_bank("test")["voices"]}


def test_every_cell_is_there_in_order_and_complete(built):
    rows = load_rows(built / "test.jsonl")
    assert [r["conversation"]["id"] for r in rows] == [f"{c.name}-{n:04d}" for c in TEST_CELLS for n in (1, 2, 3)]
    assert all(m["text"] for r in rows for m in r["messages"])


def test_noisy_conversations_have_the_carts_of_their_clean_source(built):
    rows = {r["conversation"]["id"]: r for r in load_rows(built / "test.jsonl")}
    noisy = [r for r in rows.values() if r["conversation"]["noise_tier"]]
    assert len(noisy) == 24
    for row in noisy:
        source = rows[row["conversation"]["source_id"]]
        assert row["conversation"]["turns"] == source["conversation"]["turns"]
        assert [m["clean"] for m in row["messages"]] == [m["text"] for m in source["messages"]]
        assert row["conversation"]["id"].startswith("noise%d-" % row["conversation"]["noise_tier"])


def test_building_again_gives_the_same_file_and_never_overwrites(built, tmp_path):
    again = tmp_path / "again"
    benchmark.build(again, "0.1", 7, tuple(replace(c, n=3) for c in TEST_CELLS), processes=2)
    assert (again / "test.jsonl").read_bytes() == (built / "test.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        benchmark.build(again, "0.1", 7, (), processes=1)


def test_a_changed_file_is_noticed(built, tmp_path):
    assert benchmark.verify(built) == []
    copy = tmp_path / "copy"
    copy.mkdir()
    text = (built / "test.jsonl").read_text()
    (copy / "test.jsonl").write_text(text.replace("a", "b", 1))
    (copy / "manifest.json").write_text((built / "manifest.json").read_text())
    assert benchmark.verify(copy)


@pytest.mark.parametrize("folder", FROZEN, ids=str)
def test_the_frozen_benchmark_is_unchanged(folder):
    assert benchmark.verify(folder) == []
    assert json.loads((folder / "manifest.json").read_text())["conversations"] == 7600
