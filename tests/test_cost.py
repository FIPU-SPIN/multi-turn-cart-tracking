"""Time and energy are measured one request at a time."""
from pathlib import Path

import pytest

from evaluation.cost import Meter, chosen, measure
from evaluation.runner import Answer
from writer.work import load_rows


@pytest.fixture(scope="module")
def rows():
    return load_rows(Path("data/benchmark-1.0/test.jsonl"))


def test_ten_messages_from_every_cell_of_the_main_grid(rows):
    picked = chosen(rows, 100)
    cells = [r["conversation"]["id"].rsplit("-", 1)[0] for r in picked]
    assert len({r["conversation"]["id"] for r in picked}) == 100
    assert all(len(r["messages"]) == 10 for r in picked)
    assert sorted(cells.count(c) for c in set(cells)) == [16, 16, 17, 17, 17, 17]
    assert chosen(rows, 106)[:100] == picked


def test_every_message_gets_its_own_cost(rows):
    seen, joules, clock = [], iter([0, 5, 5, 25] * 100), iter([0, 1, 1, 4] * 100)

    def model(chats):
        seen.append(len(chats))
        return [Answer('{"cart": []}', 9, 4, "stop", 7)]

    meter = Meter(model, lambda: next(joules), lambda: next(clock))
    results = measure(chosen(rows, 2), "A", meter)
    assert seen == [1] * 20
    assert [r["id"] for r in results] == [r["conversation"]["id"] for r in chosen(rows, 2)]
    first, second = results[0]["turns"][:2]
    assert (first["seconds"], first["joules"], first["cached"], first["prompt_tokens"], first["tokens"]) == (1, 5, 7, 9, 4)
    assert (second["seconds"], second["joules"]) == (3, 20)


def test_two_requests_at_once_are_refused():
    with pytest.raises(ValueError):
        Meter(lambda chats: [], lambda: 0)([[], []])
