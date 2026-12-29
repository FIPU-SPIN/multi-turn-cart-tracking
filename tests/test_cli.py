import hashlib
import json
from dataclasses import asdict

import pytest

from sim.cli import main
from sim.conversation import conversation_from_dict


@pytest.fixture(scope="module")
def catalogs(make_catalog, tmp_path_factory):
    folder = tmp_path_factory.mktemp("catalogs")
    for prefix in ("known", "unseen"):
        entries = [asdict(product) for product in make_catalog(prefix)]
        (folder / f"{prefix}.json").write_text(json.dumps(entries), encoding="utf-8")
    return folder


def build(catalogs, split, out, *extra):
    train = str(catalogs / "known.json")
    return main(
        ["build", "--split", split, "--train-catalog", train, "--seed", "5", "--out", str(out)]
        + list(extra)
    )


def read(path):
    rows = path.read_text(encoding="utf-8").splitlines()
    return [conversation_from_dict(json.loads(row)) for row in rows]


def test_build_writes_the_data_and_a_manifest(catalogs, tmp_path):
    out = tmp_path / "pilot"
    build(catalogs, "pilot", out)
    assert len(read(out / "pilot.jsonl")) == 200
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256((out / "pilot.jsonl").read_bytes()).hexdigest()
    assert manifest["files"] == {"pilot.jsonl": digest}
    assert manifest["cells"]["pilot-t5-L2"] == {"conversations": 40, "turns": 200}
    assert manifest["seed"] == 5 and manifest["split"] == "pilot"
    catalog = hashlib.sha256((catalogs / "known.json").read_bytes()).hexdigest()
    assert manifest["catalogs"] == {"train": catalog}
    assert manifest["date"] and "git_commit" in manifest


def test_the_same_seed_gives_the_same_file(catalogs, tmp_path):
    for name in ("one", "two"):
        build(catalogs, "pilot", tmp_path / name)
    files = [(tmp_path / name / "pilot.jsonl").read_bytes() for name in ("one", "two")]
    assert files[0] == files[1]


def test_training_and_validation_are_separate_files(catalogs, tmp_path):
    out = tmp_path / "trainval"
    build(catalogs, "trainval", out)
    assert len(read(out / "train.jsonl")) == 4000 and len(read(out / "val.jsonl")) == 400
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["files"]) == {"train.jsonl", "val.jsonl"}


def test_an_existing_folder_is_never_touched(catalogs, tmp_path, capsys):
    out = tmp_path / "pilot"
    out.mkdir()
    (out / "notes.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        build(catalogs, "pilot", out)
    assert error.value.code != 0 and "already exists" in capsys.readouterr().err
    assert [p.name for p in out.iterdir()] == ["notes.txt"]


def test_the_test_set_needs_held_out_products(catalogs, tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        build(catalogs, "test", tmp_path / "test")
    assert error.value.code != 0 and "--heldout-catalog" in capsys.readouterr().err
    assert not (tmp_path / "test").exists()


def test_show_prints_readable_conversations(catalogs, tmp_path, capsys):
    build(catalogs, "pilot", tmp_path / "pilot")
    capsys.readouterr()
    main(["show", str(tmp_path / "pilot" / "pilot.jsonl"), "--n", "2"])
    text = capsys.readouterr().out
    assert "pilot-t1-L1-0001" in text and "pilot-t1-L1-0002" in text
    assert "pilot-t1-L1-0003" not in text
