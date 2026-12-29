from sim.schema import Line, Op
from sim.trace import Trace


def add(product):
    return Op("add", product, 1)


def trace_of(*turns):
    trace = Trace()
    for ops in turns:
        trace.play(ops)
    return trace


BASE = ([add("a")], [add("b")], [add("c")])


def test_play_applies_a_turn_and_records_the_cart():
    trace = Trace()
    result = trace.play([add("a")])
    assert result.cart == (Line("a", 1),)
    trace.play([Op("undo")])
    assert trace.carts == [(), (Line("a", 1),), ()]


def test_ordinals_need_both_readings_to_agree():
    assert trace_of([add("a")]).ordinal_positions() == ()
    assert trace_of(*BASE).ordinal_positions() == (1, 2, 3)
    assert trace_of(*BASE, [Op("remove", "b")]).ordinal_positions() == (1,)
    assert trace_of(*BASE, [Op("remove", "a")]).ordinal_positions() == ()
    assert trace_of([add("a")], [add("b")], [Op("undo")], [add("c")]).ordinal_positions() == (1,)


def test_changing_a_line_keeps_its_place():
    trace = trace_of(*BASE, [Op("update", "b", 4)], [add("a")], [Op("remove", "a", 1)])
    assert trace.ordinal_positions() == (1, 2, 3)


def test_no_ordinals_once_line_order_is_uncertain():
    assert trace_of(*BASE, [Op("remove", "a")], [Op("undo")]).ordinal_positions() == ()
    assert trace_of(*BASE, [Op("clear")], [Op("undo")], [add("d")]).ordinal_positions() == ()
    assert trace_of(*BASE, [Op("undo"), add("d")]).ordinal_positions() == ()


def test_it_means_the_single_line_of_the_previous_turn():
    a, b = [add("a")], [add("b")]
    assert Trace().previous_line() is None
    assert trace_of(a, b).previous_line() == 1
    assert trace_of(a, b, [Op("update", "a", 3)]).previous_line() == 0
    assert trace_of(a, b, [add("a")]).previous_line() == 0
    assert trace_of([add("a"), add("b")]).previous_line() is None
    assert trace_of(a, [Op("remove", "a")]).previous_line() is None
    assert trace_of(a, [Op("clear")]).previous_line() is None
    assert trace_of(a, b, [Op("undo")]).previous_line() is None
    assert trace_of(a, [Op("undo"), add("b")]).previous_line() == 0


def test_a_removal_before_the_line_shifts_it():
    trace = trace_of(*BASE, [Op("remove", "a"), Op("update", "c", 2)])
    assert trace.previous_line() is None
    trace = trace_of([Op("add", "a", 1), Op("add", "b", 1)], [Op("update", "b", 2)])
    assert trace.previous_line() == 1
