from evaluation.cost_tables import summary


def test_means_and_the_seconds_of_each_message_number():
    turn = lambda s: {"seconds": s, "joules": 10 * s, "prompt_tokens": 100, "cached": None, "tokens": 5}
    found = summary([{"turns": [turn(1), turn(2)]}, {"turns": [turn(3), turn(6)]}])
    assert found["seconds"] == 3 and found["joules"] == 30 and found["cached"] == 0
    assert found["seconds by message"] == [2, 4]
    assert found["median seconds"] == 3 and found["95% seconds"] == 6 and found["messages"] == 4
