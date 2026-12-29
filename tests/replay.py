"""A second implementation of the cart rules, for tests only.

It works on the stored JSON form and must never import anything from `sim`, so that a
mistake in sim.cart or sim.trace cannot hide in both.
"""
import copy

ATTRIBUTES = ("brand", "size", "variant")


def replay_problems(conv: dict) -> list[str]:
    problems = []
    history = [[]]  # carts after each turn; every line carries its creation number
    created = 0
    previous_numbers = set()
    for number, turn in enumerate(conv["turns"], start=1):
        start = history[-1]
        cart = copy.deepcopy(start)
        numbers = set()
        for op, ref in zip(turn["ops"], turn["refs"]):
            if op["action"] == "undo":
                cart, numbers = copy.deepcopy(history[-2]), set()
                continue
            if op["action"] == "clear":
                numbers |= {line["number"] for line in cart}
                cart = []
                continue
            line = _target(cart, op)
            if line is None:
                if op["action"] != "add":
                    problems.append(f"turn {number}: nothing to {op['action']}")
                    continue
                line = {k: copy.deepcopy(op[k]) for k in ("product", "unit", "attributes")}
                line.update(quantity=0, number=created)
                created += 1
                cart.append(line)
            numbers.add(line["number"])
            _apply(cart, line, op)
            if ref["kind"] == "ordinal":
                k = ref["position"] - 1
                # Creation numbers have no gap before k: nothing added earlier has gone.
                if start[k]["number"] != line["number"] or line["number"] != k:
                    problems.append(f"turn {number}: ordinal has two readings")
            if ref["kind"] == "pronoun" and previous_numbers != {line["number"]}:
                problems.append(f"turn {number}: pronoun has no single meaning")
        stored = [dict(line) for line in turn["cart"]]
        if stored != [{k: v for k, v in line.items() if k != "number"} for line in cart]:
            problems.append(f"turn {number}: different cart")
        history.append(cart)
        previous_numbers = numbers
    return problems


def _target(cart, op):
    lines = [line for line in cart if line["product"] == op["product"]]
    if op["action"] == "add":
        lines = [
            line
            for line in lines
            if line["unit"] == op["unit"] and line["attributes"] == op["attributes"]
        ]
        return lines[0] if lines else None
    stated = {k: op["attributes"][k] for k in ATTRIBUTES if op["attributes"][k] is not None}
    matching = [line for line in lines if stated.items() <= line["attributes"].items()]
    if len(matching) == 1:
        return matching[0]
    if op["action"] == "update" and not matching and len(lines) == 1:
        return lines[0]
    return None


def _apply(cart, line, op):
    if op["action"] == "add":
        line["quantity"] += op["quantity"]
    elif op["action"] == "remove":
        line["quantity"] -= line["quantity"] if op["quantity"] is None else op["quantity"]
        if line["quantity"] <= 0:
            cart.remove(line)
    else:
        for key in ("quantity", "unit"):
            if op[key] is not None:
                line[key] = op[key]
        for key in ATTRIBUTES:
            if op["attributes"][key] is not None:
                line["attributes"][key] = op["attributes"][key]
