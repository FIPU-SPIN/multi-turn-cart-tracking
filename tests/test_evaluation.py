"""The evaluation: prompts, the turn loop and the scores."""
import json
from dataclasses import replace

import pytest

from evaluation import prompts, score
from evaluation.runner import Answer, read_answer, run_setup
from sim.catalog import load_catalog
from sim.cart import apply_turn
from sim.cells import BASE
from sim.conversation import Spec
from sim.generate import generate_cell
from sim.schema import LEVELS, cart_to_json, ops_to_json
from writer import work
from writer.bank import fill, load_bank

CATALOG = load_catalog("data/catalog/train.json")
PRODUCTS = {p.name: p for p in CATALOG}
SPECS = [Spec(4, "L1", "mixed"), Spec(5, "L3", "mixed"), replace(BASE, ops_per_turn=(2, 3))]
SETUPS, MODES = prompts.SETUPS, ("free", "gold")


@pytest.fixture(scope="module")
def rows():
    rows = work.new_rows([c for i, s in enumerate(SPECS) for c in generate_cell(s, CATALOG, 4, f"e{i}", f"e{i}")])
    fill(rows, load_bank("train"), PRODUCTS, 1)
    return rows


class Scripted:
    """Answers with the gold answer, except where wrong(conversation, turn) gives another text."""

    def __init__(self, rows, setup, wrong=lambda c, t: None):
        self.jobs, self.setup, self.wrong, self.chats, self.turn = rows, setup, wrong, [], 0

    def __call__(self, chats):
        t, out = self.turn, []
        convs = [work._conv(r) for r in self.jobs]
        for n, conv in enumerate(convs):
            if t < len(conv.turns):
                turn, level = conv.turns[t], conv.spec.level
                gold = cart_to_json(turn.cart, level) if self.setup == "A" else ops_to_json(turn.ops, level)
                out.append(Answer(self.wrong(n, t) or json.dumps(gold), 1, 1, "stop"))
        assert len(out) == len(chats)
        self.turn += 1
        self.chats.append(chats)
        return out


@pytest.mark.parametrize("setup", SETUPS)
@pytest.mark.parametrize("mode", MODES)
def test_correct_answers_score_full_marks(rows, setup, mode):
    result = run_setup(rows, setup, mode, Scripted(rows, setup))
    scored = score.turns(rows, result)
    assert scored and all(s["correct"] for s in scored)
    assert score.summary(scored)["conversations"] == 1.0


@pytest.mark.parametrize("setup", SETUPS)
def test_a_broken_answer_keeps_the_previous_cart_and_counts_as_a_format_error(rows, setup):
    result = run_setup(rows, setup, "free", Scripted(rows, setup, lambda c, t: "sorry?" if (c, t) == (0, 0) else None))
    first = score.turns(rows, result)[0]
    assert not first["correct"] and first["error"] == "format" and result[0]["turns"][0]["cart"] == {"cart": []}


def test_errors_carry_over_only_when_free_running(rows):
    bad = lambda c, t: json.dumps({"operations": []}) if t == 0 else None
    free = score.turns(rows, run_setup(rows, "C", "free", Scripted(rows, "C", bad)))
    gold = score.turns(rows, run_setup(rows, "C", "gold", Scripted(rows, "C", bad)))
    later = lambda scored: [s["correct"] for s in scored if s["turn"] > 1]
    assert all(later(gold)) and not all(later(free))


def test_setup_c_sees_one_message_of_the_past_and_the_others_see_all(rows):
    seen = {}
    for setup in SETUPS:
        model = Scripted(rows, setup)
        run_setup(rows, setup, "free", model)
        seen[setup] = model.chats[3][0]
    texts = [m["text"] for m in rows[0]["messages"]]
    opening = prompts.opening("C", "L1")
    assert seen["C"][:-1] == opening and [m["role"] for m in opening[1:]] == ["user", "assistant"] * 12
    last = seen["C"][-1]["content"]
    assert texts[3] in last and texts[2] in last and texts[0] not in last and texts[1] not in last
    for setup in "AB":
        assert [m["content"] for m in seen[setup][1::2]] == texts[:4]


@pytest.mark.parametrize(
    "text, ok",
    [("{\"cart\": []}", True), ("```json\n{\"cart\": []}\n```", True), ("Here: {\"cart\": []}", False),
     ("{\"cart\": [{\"product\": \"figs\", \"quantity\": \"2\"}]}", False), ("{\"operations\": []}", False)],
)
def test_only_clean_json_of_the_right_shape_counts(text, ok):
    assert (read_answer(text, "A", "L1") is not None) == ok


@pytest.mark.parametrize("level", LEVELS)
def test_the_examples_are_correct_and_show_every_action(level):
    actions = set()
    for talk in prompts.examples(level):
        carts = [()]
        for text, ops in talk:
            result = apply_turn(carts, ops)
            assert not result.errors, (text, result.errors)
            carts.append(result.cart)
            for op in ops:
                actions.add(op.action)
                if op.product:
                    product = PRODUCTS[op.product]
                    assert op.unit is None or op.unit in product.units
                    a = op.attributes
                    assert a.brand in (None, *product.brands) and a.size in (None, *product.sizes)
                    assert a.variant in (None, *product.variants)
    assert actions == {"add", "remove", "update", "undo", "clear"}


def test_every_setup_and_level_has_its_own_prompt_with_the_examples():
    made = {prompts.system(s, l) for s in SETUPS for l in LEVELS}
    assert len(made) == 9
    for level in LEVELS:
        first = prompts.examples(level)[0][0][0]
        assert all(any(first in m["content"] for m in prompts.opening(s, level)) for s in SETUPS)
        assert ("hot dogs" in prompts.system("B", level)) == (level == "L3")
        assert ("\"attributes\"" in prompts.system("A", level)) == (level == "L3")


def test_an_unsaid_unit_is_not_shown_in_the_correct_history(rows):
    for row in rows:
        for turn in work._conv(row).turns:
            for op in prompts.said_ops(turn.ops):
                assert op.quantity is not None or op.unit is None


def test_the_report_reads_saved_results(rows, tmp_path, monkeypatch, capsys):
    from evaluation import report

    data = tmp_path / "clean.jsonl"
    work.save_rows(data, rows)
    for setup in SETUPS:
        for mode in MODES:
            work.save_rows(tmp_path / f"gemma4-12b-{setup}-{mode}.jsonl", run_setup(rows, setup, mode, Scripted(rows, setup)))
    monkeypatch.setattr("sys.argv", ["report", str(data), str(tmp_path)])
    report.main()
    assert "| gemma4-12b | A | 100% (100-100) |" in capsys.readouterr().out


def test_the_scores_find_their_conversations_by_id(rows):
    """From correct history only a part of the benchmark is run."""
    part = rows[4:8]
    result = run_setup(part, "B", "gold", Scripted(part, "B"))
    scored = score.turns(rows, result)
    assert len(scored) == sum(len(r["messages"]) for r in part) and all(s["correct"] for s in scored)


def test_only_the_chosen_cells_run_from_correct_history(rows):
    from evaluation.run import rows_for

    assert rows_for(rows, "free", "e1-") == rows
    assert [r["conversation"]["id"][:3] for r in rows_for(rows, "gold", "e1-")] == ["e1-"] * 4


def test_a_changed_benchmark_is_not_evaluated(tmp_path):
    from evaluation.run import benchmark_of
    from writer.benchmark import _hash

    data = tmp_path / "test.jsonl"
    data.write_text("{}\n")
    assert benchmark_of(data) is None
    manifest = {"version": "9.9", "sha256": _hash(data)}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert benchmark_of(data) == manifest
    data.write_text("{ }\n")
    with pytest.raises(SystemExit):
        benchmark_of(data)


def test_mcnemar_and_holm_give_the_textbook_values():
    from evaluation.tables import holm, mcnemar

    assert mcnemar([True] * 5 + [False] * 5, [True] * 5 + [False] * 5) == 1.0
    assert mcnemar([True] * 6, [False] * 6) == pytest.approx(2 / 2**6)
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_recovery_counts_correct_carts_right_after_a_wrong_one():
    from evaluation.tables import recovery

    turns = [dict(id="a", turn=n, correct=c) for n, c in enumerate((True, False, False, True, False), start=1)]
    assert recovery(turns) == (1, 2)


def test_the_benchmark_tables_read_saved_results(tmp_path, monkeypatch, capsys):
    from evaluation import tables
    from sim.cells import TEST_CELLS
    from writer import benchmark

    benchmark.build(tmp_path / "b", "0.1", 3, tuple(replace(c, n=2) for c in TEST_CELLS), processes=4)
    data = tmp_path / "b" / "test.jsonl"
    rows = work.load_rows(data)
    core = [r for r in rows if r["conversation"]["id"].startswith("core-")]
    for setup in SETUPS:
        for mode, part in (("free", rows), ("gold", core)):
            wrong = lambda c, t: "no" if (c, t) == (0, 0) else None
            work.save_rows(tmp_path / f"gemma4-12b-{setup}-{mode}.jsonl", run_setup(part, setup, mode, Scripted(part, setup, wrong)))
    monkeypatch.setattr("sys.argv", ["tables", str(data), str(tmp_path)])
    tables.main()
    out = capsys.readouterr().out
    # 21 cells of 2 conversations have 222 messages; one message in one conversation is wrong
    line = next(x for x in out.splitlines() if x.startswith("| gemma4-12b | A |"))
    assert "| 99.5% (" in line and "| 99.5% | 97.6% |" in line


@pytest.mark.parametrize("setup", SETUPS)
def test_the_models_are_told_to_correct_misspelled_product_names(setup):
    """The gold cart of a message with typing errors has the correct name."""
    for level in ("L1", "L2", "L3"):
        text = prompts.system(setup, level)
        assert "Write product names as the user does, but correct spelling mistakes." in text
        assert "exactly as the user does" not in text


def test_the_lenient_score_changes_only_the_comparison_of_carts(rows):
    rows = [r for r in rows if r["conversation"]["spec"]["level"] == "L3"]
    result = run_setup(rows, "A", "gold", Scripted(rows, "A"))
    for r in result:
        for turn in r["turns"]:
            for item in turn["cart"]["cart"]:
                words = [item["attributes"]["variant"], item["product"]]
                item["product"], item["attributes"]["variant"] = " ".join(w for w in words if w), None
    strict, lenient = score.turns(rows, result), score.turns(rows, result, score.same_words)
    assert all(s["correct"] for s in lenient) and not all(s["correct"] for s in strict)
    result[0]["turns"][0]["valid"] = False
    assert not score.turns(rows, result, score.same_words)[0]["correct"]
