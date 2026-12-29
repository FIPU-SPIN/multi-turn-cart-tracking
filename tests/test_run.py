import json

import pytest

from sim.catalog import load_catalog
from writer import work
from writer.report import pattern
from writer.run import REVISIONS, WRITERS, final_answer, main, trial_cells


@pytest.mark.parametrize(
    "raw, answer",
    [
        ("Add 5 figs.", "Add 5 figs."),
        ("<|channel|>analysis<|message|>Hm<|end|><|start|>assistant<|channel|>final<|message|>Add 5 figs.<|return|>", "Add 5 figs."),
        ("<|channel|>analysis<|message|>never finished", ""),
        ('{"operations": []}</s>', '{"operations": []}'),
    ],
)
def test_only_the_final_answer_is_used(raw, answer):
    assert final_answer(raw) == answer


def test_the_trial_covers_every_type_with_training_products():
    cells = trial_cells()
    assert {c.products for c in cells} == {"train"} and len(cells) == 13


def test_new_and_noise_write_their_files_and_never_overwrite(tmp_path):
    out = tmp_path / "trial"
    main(["new", "--split", "trial", "--seed", "1", "--out", str(out)])
    rows = work.load_rows(out / "clean.jsonl")
    assert len(rows) == 55
    with pytest.raises(SystemExit):
        main(["new", "--split", "trial", "--seed", "1", "--out", str(out)])
    for row in rows:
        for message in row["messages"]:
            message.update(text="Add twelve figs", source="writer", agreed=True)
    work.save_rows(out / "clean.jsonl", rows)
    main(["noise", str(out / "clean.jsonl"), "--tier", "1", "--cell", "trial-pilot-t5", "--seed", "1"])
    assert len(work.load_rows(out / "noise1.jsonl")) == 3


def test_the_manifest_names_the_writer_and_the_large_one_is_the_default(tmp_path):
    for choice, name in ((None, "openai/gpt-oss-120b"), ("small", "openai/gpt-oss-20b")):
        out = tmp_path / str(choice)
        extra = ["--writer", choice] if choice else []
        main(["new", "--split", "trial", "--seed", "1", "--out", str(out), *extra])
        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["writer"] == name and manifest["revisions"][name] == REVISIONS[name]
    assert set(WRITERS.values()) < set(REVISIONS)


def test_patterns_hide_what_is_said_and_keep_how():
    products = list(load_catalog("data/catalog/train.json"))
    a, b = pattern("Add 12 raspberries, please!", products), pattern("add a dozen peaches please", products)
    assert a == b == "add N P please"


def test_the_bank_writes_the_messages_and_the_spoken_noise_without_a_model(tmp_path):
    out = tmp_path / "bank"
    main(["new", "--split", "trial", "--seed", "1", "--writer", "bank", "--out", str(out)])
    main(["noise", str(out / "clean.jsonl"), "--tier", "2", "--cell", "trial-pilot-t5", "--seed", "1"])
    for name, n in (("clean", 55), ("noise2", 3)):
        rows = work.load_rows(out / f"{name}.jsonl")
        assert len(rows) == n and all(m["text"] for r in rows for m in r["messages"])
    manifest = json.loads((out / "manifest.json").read_text())
    assert "written in advance" in manifest["writer"] and "reader" not in manifest
