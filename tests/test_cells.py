from collections import Counter

import pytest

from sim.cells import PILOT_CELLS, TEST_CELLS, build_cells, build_train_val, describe
from sim.schema import LEVELS
from sim.validate import check_conversation

SEED = 11


@pytest.fixture(scope="module")
def train(make_catalog):
    return make_catalog("known", 80)


@pytest.fixture(scope="module")
def heldout(make_catalog):
    return make_catalog("unseen", 80)


@pytest.fixture(scope="module")
def test_set(train, heldout):
    return build_cells(TEST_CELLS, train, heldout, SEED)


@pytest.fixture(scope="module")
def pilot(train, heldout):
    return build_cells(PILOT_CELLS, train, heldout, SEED)


@pytest.fixture(scope="module")
def train_val(train):
    return build_train_val(train, SEED)


def problems(convs, catalog):
    products = {p.name: p for p in catalog}
    return {c.id: found for c in convs if (found := check_conversation(c, products))}


def test_test_set_has_the_designed_size(test_set):
    assert len(TEST_CELLS) == 38
    assert len(test_set) == 7600
    assert len({c.id for c in test_set}) == 7600
    assert sum(len(c.turns) for c in test_set) == 38800
    assert sum(len(c.turns) for c in test_set if c.id.startswith("core-")) == 22200


def test_test_set_parts_have_the_planned_sizes(test_set):
    parts = Counter(c.id.split("-")[0].rstrip("12") for c in test_set)
    assert parts == {"core": 4200, "corr": 1200, "ops": 400, "noise": 1600, "seen": 200}
    names = {cell.name for cell in TEST_CELLS}
    assert {"core-t1-L1-explicit", "core-t10-L3-mixed", "corr-product-across"} <= names
    assert {"ops-2-3", "ops-4-5", "noise1-t5", "noise2-t10", "seen"} <= names
    for cell in TEST_CELLS:
        if not cell.name.startswith(("core-", "noise")):
            assert (cell.spec.turns, cell.spec.level, cell.spec.references) == (5, "L2", "mixed")


def test_only_the_seen_cell_uses_training_products(test_set, train, heldout):
    seen = [c for c in test_set if c.id.startswith("seen-")]
    rest = [c for c in test_set if not c.id.startswith("seen-")]
    assert problems(seen, train) == {}
    assert problems(rest, heldout) == {}


def test_noise_conversations_are_copies_of_core_conversations(test_set):
    by_id = {c.id: c for c in test_set}
    noisy = [c for c in test_set if c.noise_tier]
    assert Counter(c.noise_tier for c in noisy) == {1: 800, 2: 800}
    assert Counter(c.spec.turns for c in noisy) == {1: 400, 3: 400, 5: 400, 10: 400}
    assert len({(c.noise_tier, c.source_id) for c in noisy}) == 1600
    for conv in noisy:
        source = by_id[conv.source_id]
        assert source.turns == conv.turns and source.spec == conv.spec
        assert source.noise_tier == 0 and conv.spec.level == "L2"
        assert conv.spec.references == ("explicit" if conv.spec.turns == 1 else "mixed")


def test_pilot(pilot, train):
    assert [(c.spec.turns, c.spec.level, c.n) for c in PILOT_CELLS] == [
        (1, "L1", 40),
        (1, "L3", 40),
        (5, "L2", 40),
        (10, "L1", 40),
        (10, "L3", 40),
    ]
    assert all(c.products == "train" for c in PILOT_CELLS)
    assert "pilot-t5-L2" in {c.name for c in PILOT_CELLS}
    assert len(pilot) == 200 and problems(pilot, train) == {}


def test_training_and_validation_sizes_and_rules(train_val, train):
    training, validation = train_val
    assert (len(training), len(validation)) == (4000, 400)
    assert len({c.id for c in training + validation}) == 4400
    assert problems(training + validation, train) == {}
    keys = [tuple(t.ops for t in c.turns) for c in training + validation]
    assert len(set(keys)) == 4400


def test_training_covers_everything(train_val):
    training, _ = train_val
    turns = Counter(c.spec.turns for c in training)
    assert set(turns) == set(range(1, 11)) and min(turns.values()) > 300
    assert set(Counter(c.spec.level for c in training)) == set(LEVELS)
    assert set(Counter(c.noise_tier for c in training)) == {0, 1, 2}
    corrections = Counter(c.spec.correction for c in training if c.spec.correction)
    long = [c for c in training if c.spec.turns >= 3]
    assert len(corrections) == 6
    assert 0.20 < sum(corrections.values()) / len(long) < 0.30
    several = Counter(c.spec.ops_per_turn for c in training if c.spec.ops_per_turn != (1, 1))
    assert set(several) == {(2, 3), (4, 5)}
    assert 0.10 < sum(several.values()) / (4000 - sum(corrections.values())) < 0.20
    mixed = sum(c.spec.references == "mixed" for c in training if c.spec.turns > 1)
    assert 0.45 < mixed / sum(c.spec.turns > 1 for c in training) < 0.55


def test_a_cell_does_not_depend_on_the_other_cells(test_set, train, heldout):
    alone = [cell for cell in TEST_CELLS if cell.name == "corr-action-same"]
    built = build_cells(alone, train, heldout, SEED)
    assert built == [c for c in test_set if c.id.startswith("corr-action-same-")]


def test_test_products_may_not_be_training_products(train, heldout):
    with pytest.raises(ValueError, match="known 03"):
        build_cells(PILOT_CELLS, train, (*heldout, train[2]), SEED)


def test_describe_shows_every_turn_reference_and_cart(test_set):
    corrected = next(c for c in test_set if c.id.startswith("corr-quantity-across-"))
    text = describe(corrected)
    assert corrected.id in text
    for line in corrected.turns[-1].cart:
        assert line.product in text
    assert sum(row.lstrip().startswith("cart:") for row in text.splitlines()) == 5
    assert "corrects the quantity" in text
