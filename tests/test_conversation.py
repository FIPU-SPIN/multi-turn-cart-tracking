import json

from sim.conversation import (
    Conversation,
    Correction,
    Reference,
    Spec,
    Turn,
    conversation_from_dict,
    conversation_to_dict,
)
from sim.schema import Attributes, Line, Op

PLAIN = Line("bread", 1, "jar", Attributes(variant="plain"))
SWEET = Line("bread", 1, "jar", Attributes(variant="sweet"))


def test_a_conversation_survives_json():
    explicit = Reference("explicit")
    conv = Conversation(
        id="corr-quantity-across-0001",
        spec=Spec(4, "L3", "mixed", ("quantity", "across")),
        turns=(
            Turn((Op("add", "bread", 1, "jar", PLAIN.attributes),), (explicit,), (PLAIN,), ()),
            Turn(
                (Op("add", "bread", 1, "jar", SWEET.attributes),),
                (Reference("same_but", base=PLAIN, changed="variant"),),
                (PLAIN, SWEET),
                (),
            ),
            Turn(
                (Op("remove", "bread", None, "jar", PLAIN.attributes),),
                (Reference("ordinal", position=1),),
                (SWEET,),
                (),
            ),
            Turn(
                (Op("undo"), Op("add", "eggs", 6)),
                (Reference("correction"), Reference("correction")),
                (PLAIN, SWEET, Line("eggs", 6)),
                ("undo",),
                Correction("quantity", "across", Op("add", "eggs", 5)),
            ),
        ),
        noise_tier=2,
        source_id="core-t5-L2-mixed-0001",
    )
    text = json.dumps(conversation_to_dict(conv))
    assert conversation_from_dict(json.loads(text)) == conv


def test_defaults_survive_json():
    conv = Conversation(
        "a-0001",
        Spec(1, "L1", "explicit", None, (4, 5)),
        (Turn((Op("add", "milk", 2),), (Reference("explicit"),), (Line("milk", 2),), ()),),
    )
    assert conversation_from_dict(json.loads(json.dumps(conversation_to_dict(conv)))) == conv
