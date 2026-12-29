"""Follows each cart line over time, to tell which ordinals and pronouns are unambiguous."""
from __future__ import annotations

from collections.abc import Sequence

from sim.cart import TurnResult, apply_turn
from sim.schema import Cart, Op


class Trace:
    def __init__(self) -> None:
        self.carts: list[Cart] = [()]
        self._ids: list[list[int]] = [[]]  # line numbers in the cart after each turn
        self._created: list[int] = []  # every line number ever given out, never shrinks
        self._touched: set[int] = set()  # line numbers the previous turn worked on
        self._previous_effects: set[str] = set()
        self._order_certain = True

    def play(self, ops: Sequence[Op]) -> TurnResult:
        """Apply one turn and record it."""
        result = apply_turn(self.carts, ops)
        ids = list(self._ids[-1])
        touched: set[int] = set()
        effects: set[str] = set()
        for op_result in result.results:
            if op_result.effect is None:
                continue
            effects.add(op_result.effect)
            if op_result.effect == "undone":
                ids = list(self._ids[-2])
                touched = set()
            elif op_result.effect == "cleared":
                touched.update(ids)
                ids = []
            elif op_result.effect == "appended":
                ids.append(len(self._created))
                self._created.append(ids[-1])
                touched.add(ids[-1])
            elif op_result.effect == "removed":
                touched.add(ids.pop(op_result.index))
            else:
                touched.add(ids[op_result.index])
        # An equally correct answer (remove and add again) could order the lines differently.
        if "undone" in effects and (len(ops) > 1 or self._previous_effects & {"removed", "cleared"}):
            self._order_certain = False
        self.carts.append(result.cart)
        self._ids.append(ids)
        self._touched = touched
        self._previous_effects = effects
        return result

    def ordinal_positions(self) -> tuple[int, ...]:
        """1-based k where "the k-th added" and "the k-th in the cart now" are the same line."""
        ids = self._ids[-1]
        if len(ids) < 2 or not self._order_certain:
            return ()
        return tuple(k + 1 for k, number in enumerate(ids) if self._created[k] == number)

    def previous_line(self) -> int | None:
        """0-based position of the one line the previous turn was about, if there is one."""
        ids = self._ids[-1]
        if len(self._touched) != 1:
            return None
        (number,) = self._touched
        return ids.index(number) if number in ids else None
