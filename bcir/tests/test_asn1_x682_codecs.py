"""X.682 on every encoding rule: an open type read once the component that tells its type is, or by the type that its
own constraint names (X.680 51.6), and what a string with a contents constraint has in it.

A component relation constraint makes one component's type depend on another's value (X.682 10.19), which may stand after
it, structures up, or in an alternative of a CHOICE; a contents constraint makes a string's octets an encoding, by the
rules the string is encoded with (11.4) or by the ones `ENCODED BY` names (11.6). Every codec shares one account of both
(`bcir.asn1.schema`, from `placed` to `opened`), so this file asks each question of all of them: DER and BER, both forms
of PER in both variants, both forms of OER, XER, JER, and GSER. Which component a relation is with is
`test_asn1_x682`'s; the constraint checker and the value generator are asked in `test_asn1_x682_values`.
"""

from __future__ import annotations

import base64
import copy
import dataclasses
import itertools
import pickle
import re

from bcir.asn1.admit import canonical, violations
from bcir.asn1.codec import NULL, Strictness
from bcir.asn1.constraints import SingleValue, Size
from bcir.asn1.contents import named as rule_named
from bcir.asn1.generate import random_value
from bcir.asn1.gser import decode_gser, encode_gser
from bcir.asn1.jer import Base64, JerInstructions, JerRules, Name, decode_jer, encode_jer
from bcir.asn1.schema import (
    BER,
    MAX_RECURSION,
    Choice,
    Component,
    Contained,
    Enclosing,
    Later,
    Placed,
    Primitive,
    Reference,
    Sequence,
    as_contained,
    as_octets,
    read_contents,
    resolve,
)
from bcir.asn1.tags import Asn1Error, Universal
from bcir.asn1.tlv import decode_one
from bcir.asn1.tool import RULE_NAMES, carrier, decode, encode, transcode
from bcir.asn1.values import BitString
from bcir.frontends.asn1 import compile_module, lower_modules, parse_module
from bcir.tests import asn1_lower_fixtures as lf
from bcir.tests.asn1_c_codecs import by_hand
from bcir.tests.asn1_x680_rules import module

C = Contained
#: The rules `tool` writes: BER is read only.
RULES = tuple(rule for rule in RULE_NAMES if rule != "ber")
CANONICAL = ("der", "coer", "uper", "aper", "cxer", "cjer")
BASIC = {"coer": "boer", "uper": "buper", "aper": "baper", "cxer": "xer", "cjer": "jer", "der": "ber"}  # fmt: skip
TEXT = ("cxer", "xer", "cjer", "jer")
_HEAD = """KLT ::= CLASS { &id INTEGER UNIQUE, &Type }
a KLT ::= {&id 1, &Type INTEGER}
b KLT ::= {&id 2, &Type BOOLEAN}
c KLT ::= {&id 3, &Type SEQUENCE { id KLT.&id ({S}), v KLT.&Type ({S}{@id}) }}
S KLT ::= {a | b | c}
"""


def _types(body: str, tags: str = "AUTOMATIC TAGS") -> dict:
    return compile_module(module(_HEAD + body, tags), "x682").module.types


def _refusal(action, *args, **named) -> str:
    try:
        got = action(*args, **named)
    except Asn1Error as refusal:
        return str(refusal)
    raise AssertionError(f"not refused: {got!r}")


def _meant(value):
    """`value` with what an open type or a string holds in the place of a `Contained` of it, or of the octets that a
    decoder has read it from."""
    if isinstance(value, Contained):
        return _meant(value.value)
    if isinstance(value, dict):
        given = (name for name in value if not name.endswith(".resolved"))
        return {name: _meant(value.get(name + ".resolved", value[name])) for name in given}
    if isinstance(value, list):
        return [_meant(inner) for inner in value]
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], str):
        return value[0], _meant(value[1])
    return value


def _holds(kind, value, read: dict | None = None, rules=RULES, whole=True) -> dict[str, bytes]:
    """`value` under each of `rules`: it is read back as it was, with what `read` says beside it, and is written again as
    the same octets from what was read; and each encoding is transcoded into one of the same value under each other rule,
    of which a canonical one has only one. With `whole` every open type and string in it was read, where the value is not
    another by a DEFAULT or by the order of a SET OF."""
    mine, octets = canonical(kind, value), {}
    for rule in rules:
        octets[rule] = data = encode(kind, value, rule)
        back = decode(kind, data, rule)
        assert canonical(kind, back, carrier(rule)) == mine, (rule, value, data, back)
        for name, expected in (read or {}).items():
            assert back.get(name) == expected, (rule, name, back)
        if whole and isinstance(back, dict):  # which alone has a place for what was read
            assert _meant(back) == _meant(value), (rule, back)
        assert encode(kind, as_contained(kind, back, carrier(rule)), rule) == data, (rule, back)
        assert as_octets(kind, back, carrier(rule)) == back, (rule, back)
        if rule != "xer":  # which writes octets as digits, and a value as its element (X.693 8.5)
            assert encode(kind, back, rule) == data, (rule, back)
    if "der" in rules:
        back = decode(kind, octets["der"], "ber")
        assert canonical(kind, back) == mine, back
    for source, data in octets.items():
        for target in rules:
            made = transcode(kind, data, source, target)
            if target not in CANONICAL:  # the order of a SET OF is the source's
                assert canonical(kind, decode(kind, made, target), carrier(target)) == mine
            else:
                assert made == octets[target], (source, target, value)
    text = encode_gser(kind, value)
    assert canonical(kind, decode_gser(text, kind), carrier("ber")) == mine, text
    return octets


# --- 10.19: an open type is of the type its row has, wherever the component that selects the row is ------------------


def test_an_open_type_is_read_wherever_the_component_that_tells_its_type_is():
    types = _types("""A ::= SEQUENCE { id KLT.&id ({S}), v KLT.&Type ({S}{@id}) }
B ::= SEQUENCE { v KLT.&Type ({S}{@id}), id KLT.&id ({S}) }
D ::= SEQUENCE { id KLT.&id ({S}), l SEQUENCE OF KLT.&Type ({S}{@id}) }
E ::= SEQUENCE { id KLT.&id ({S}), c CHOICE { x KLT.&Type ({S}{@id}), y NULL } }
F ::= SEQUENCE { id KLT.&id ({S}), c SEQUENCE { v KLT.&Type ({S}{@id}) } }
G ::= SEQUENCE { id KLT.&id ({S}), l SEQUENCE OF SEQUENCE { v KLT.&Type ({S}{@id}) } }
H ::= SEQUENCE { l SEQUENCE OF CHOICE { p SEQUENCE { v KLT.&Type ({S}{@id}) }, q NULL }, id KLT.&id ({S}) }
I ::= SEQUENCE { v KLT.&Type ({S}{@c.s.id}), c CHOICE { s SET { id KLT.&id ({S}), n NULL } } }
J ::= SEQUENCE { id KLT.&id ({S}), c CHOICE { x KLT.&Type ({S}{@id}), y SEQUENCE { v KLT.&Type ({S}{@id}) } } }
K ::= SEQUENCE { id KLT.&id ({S}), h SEQUENCE { k KLT.&id ({S}), l SEQUENCE OF CHOICE { x KLT.&Type ({S}{@id}),
  y KLT.&Type ({S}{@h.k}), z SET { v KLT.&Type ({S}{@id}) }, u SET { v KLT.&Type ({S}{@h.k}) }, n NULL } } }
L ::= SEQUENCE { id KLT.&id ({S}), h SEQUENCE { k KLT.&id ({S}), c CHOICE { x KLT.&Type ({S}{@id}),
  y SEQUENCE { v KLT.&Type ({S}{@h.k}) } } } }
""")
    for name, value, read in (
        ("A", {"id": 1, "v": C(5)}, {"v.resolved": 5}),
        ("A", {"id": 2, "v": C(True)}, {"v.resolved": True}),
        ("A", {"id": 3, "v": C({"id": 1, "v": C(7)})}, None),
        ("B", {"id": 1, "v": C(5)}, {"v.resolved": 5}),
        ("B", {"id": 3, "v": C({"id": 2, "v": C(False)})}, None),
        ("D", {"id": 1, "l": [C(5), C(6)]}, {"l.resolved": [5, 6]}),
        ("D", {"id": 1, "l": []}, {"l.resolved": None}),
        ("E", {"id": 1, "c": ("x", C(5))}, {"c.resolved": ("x", 5)}),
        ("E", {"id": 1, "c": ("y", NULL)}, {"c.resolved": None}),
        ("F", {"id": 1, "c": {"v": C(5)}}, None),
        ("G", {"id": 2, "l": [{"v": C(True)}, {"v": C(False)}]}, None),
        ("H", {"id": 1, "l": [("p", {"v": C(1)}), ("q", NULL), ("p", {"v": C(300)})]}, None),
        ("I", {"v": C(True), "c": ("s", {"id": 2, "n": NULL})}, {"v.resolved": True}),
        ("J", {"id": 1, "c": ("x", C(5))}, {"c.resolved": ("x", 5)}),
        ("J", {"id": 1, "c": ("y", {"v": C(5)})}, None),
        (
            "K",
            {
                "id": 1,
                "h": {
                    "k": 2,
                    "l": [("x", C(5)), ("y", C(True)), ("z", {"v": C(6)}), ("u", {"v": C(False)}), ("n", NULL)],
                },
            },
            None,
        ),
        ("L", {"id": 1, "h": {"k": 2, "c": ("x", C(5))}}, None),
        ("L", {"id": 1, "h": {"k": 2, "c": ("y", {"v": C(True)})}}, None),
    ):  # fmt: skip
        _holds(types[name], value, read)
    # the rules of octets read a CHOICE value as a mapping too, as PER had it before it was a pair
    value = {"v": C(True), "c": ("s", {"id": 2, "n": NULL})}
    for rule in RULES:
        if rule not in TEXT:
            mapped = encode(types["I"], {**value, "c": dict([value["c"]])}, rule)
            assert mapped == encode(types["I"], value, rule), rule


def test_an_open_type_that_is_all_of_an_untagged_choice_is_read_where_the_choice_is():
    """X.681 14.2 b lets an untagged CHOICE have an open type without a tag where that is its one alternative, so that the
    CHOICE begins with whatever tag its value has. X.691 23.2 puts the alternatives of one in the order of their tags,
    and one alone needs none. OER has the tag of an alternative before it (X.696 20.1), and none is said here."""
    types = _types(
        "A ::= SEQUENCE { id KLT.&id ({S}), c CHOICE { v KLT.&Type ({S}{@id}) } }\n"
        "B ::= SEQUENCE { id KLT.&id ({S}), c CHOICE { v KLT.&Type ({S}{@id}) } OPTIONAL }\n"
        "D ::= SEQUENCE { id KLT.&id ({S}), l SEQUENCE OF CHOICE { v KLT.&Type ({S}{@id}) } }\n"
        "E ::= SET { c CHOICE { v CHOICE { v KLT.&Type } } }",
        tags="IMPLICIT TAGS",
    )
    rules = tuple(rule for rule in RULES if rule not in ("coer", "boer"))
    _holds(types["A"], {"id": 1, "c": ("v", C(5))}, {"c.resolved": ("v", 5)}, rules)
    _holds(types["B"], {"id": 2, "c": ("v", C(True))}, {"c.resolved": ("v", True)}, rules)
    _holds(types["B"], {"id": 2}, None, rules)
    listed = {"id": 1, "l": [("v", C(5)), ("v", C(600))]}
    _holds(types["D"], listed, {"l.resolved": [("v", 5), ("v", 600)]}, rules)
    # by hand, on the oracle and in the generated C, where what an open type in a CHOICE holds is octets
    tlv, field = bytes.fromhex("020105"), bytes.fromhex("0105")
    rows = []
    for name, value, *octets in (
        ("A", lambda v: {"id": 1, "c": ("v", v)}, "30 06 020101 020105", "0101 020105", "0101 020105"),
        ("B", lambda v: {"id": 1, "c": ("v", v)}, "30 06 020101 020105", "8080 81008280", "80 0101 020105"),
        ("D", lambda v: {"id": 1, "l": [("v", v)] * 2}, "30 0b 020101 30 06 020105 020105",
         "0101 02 020105 020105", "0101 02 020105 020105"),
        ("E", lambda v: {"c": ("v", ("v", v))}, "31 03 020105", "020105", "020105"),
    ):  # fmt: skip
        der, uper, aper = map(bytes.fromhex, octets)
        rows.append((name, value(tlv), {"der": der}))
        rows.append((name, value(field), {"uper": uper, "aper": aper}))
    by_hand(types, rows)
    for rule in ("coer", "boer"):
        said = _refusal(encode, types["A"], {"id": 1, "c": ("v", C(5))}, rule)
        assert "'v' shows no tag for a CHOICE to begin with" in said, (rule, said)
        said = _refusal(decode, types["A"], bytes.fromhex("0101020105"), rule)
        assert "matches no alternative" in said, (rule, said)


def test_an_open_type_of_a_set_is_read_in_the_order_of_the_tags():
    """DER orders a SET's components by tag (X.690 10.3), so the one that tells a type may come after it there and
    before it in the definition."""
    types = _types(
        "A ::= SET { id [5] KLT.&id ({S}), v [1] KLT.&Type ({S}{@id}) }\n"
        "B ::= SET { id [0] KLT.&id ({S}), v [1] KLT.&Type ({S}{@id}) }\n"
        "D ::= SET { l [3] SET OF KLT.&Type ({S}{@id}), id [9] KLT.&id ({S}), ... }",
        tags="",
    )
    octets = _holds(types["A"], {"id": 1, "v": C(5)}, {"v.resolved": 5})
    assert octets["der"].hex() == "310aa103020105a503020101"
    _holds(types["A"], {"id": 3, "v": C({"id": 1, "v": C(7)})})
    _holds(types["B"], {"id": 2, "v": C(True)}, {"v.resolved": True})
    _holds(types["D"], {"id": 1, "l": [C(5), C(600), C(6)]}, whole=False)


def test_a_row_is_selected_by_all_the_components_a_relation_names():
    """10.19: two at-notations, each of a component of its own field or both of one field."""
    types = _types("""KLW ::= CLASS { &id INTEGER UNIQUE, &n INTEGER, &V INTEGER, &Type }
w KLW ::= {&id 1, &n 10, &V {1..3}, &Type BOOLEAN}
x KLW ::= {&id 2, &n 20, &V {2 | 5}, &Type INTEGER}
W KLW ::= {w | x}
A ::= SEQUENCE { id KLW.&id ({W}), n KLW.&n ({W}), v KLW.&Type ({W}{@id, @n}) }
B ::= SEQUENCE { p KLW.&V ({W}), q KLW.&V ({W}), v KLW.&Type ({W}{@p, @q}) }
D ::= SEQUENCE { c SEQUENCE { p KLW.&V ({W}) }, d CHOICE { q KLW.&V ({W}), r NULL }, v KLW.&Type ({W}{@c.p, @d.q}) }
""")
    _holds(types["A"], {"id": 1, "n": 10, "v": C(True)}, {"v.resolved": True})
    _holds(types["B"], {"p": 2, "q": 5, "v": C(7)}, {"v.resolved": 7})
    _holds(types["B"], {"p": 1, "q": 2, "v": C(True)}, {"v.resolved": True})
    _holds(types["D"], {"c": {"p": 2}, "d": ("q", 5), "v": C(7)}, {"v.resolved": 7})
    # both rows have a 2 in &V: the components leave two types, and tell none
    value = {"p": 2, "q": 2, "v": b"\x01\x01\xff"}
    back = decode(types["B"], encode(types["B"], value, "coer"), "coer")
    assert back == value


def _of_relations(rules: tuple[str, ...]) -> None:
    """Values of generated structures with a relation in them (`lf.RelationGen`) under `rules`."""
    asked = 0
    for gen in lf.relation_modules(600, seed=1019):
        if gen.relation is None or "KLT.&Type ({S})" in gen.kinds.values():
            continue  # an open type of any row is of no one type, and the text rules have no words for it
        kind = compile_module(gen.text, "x682").module.types["A"]
        for seed in range(2):
            value = random_value(kind, seed, octets=None)
            mine = canonical(kind, value)
            for rule in rules:
                data = encode(kind, value, rule)
                back = decode(kind, data, rule)
                assert canonical(kind, back, carrier(rule)) == mine, (rule, gen.text, value, back)
                if rule not in ("xer", "jer"):
                    again = encode(kind, as_octets(kind, value, carrier(rule)), rule)
                    assert again == data, (rule, gen.text, value)
            asked += bool(gen.within(value))
    assert asked >= 60, asked


def test_generated_relations_are_resolved_under_der_and_oer():
    _of_relations(("der", "coer", "boer"))


def test_generated_relations_are_resolved_under_per():
    _of_relations(("uper", "aper", "buper", "baper"))


def test_generated_relations_are_resolved_under_the_text_rules():
    _of_relations(TEXT)


#: The rules that have octets, or their digits, for an open type of a type not told, and those that only have its value.
_OF_OCTETS = ("der", "coer", "boer", "uper", "aper", "buper", "baper", "xer")
_OF_VALUES = ("jer", "cjer", "cxer")
FIVE = b"\x02\x01\x05"


def _stays(kind, value) -> None:
    """`value` has an open type of a type that nothing tells: its octets stay on every binary rule, and it is refused by
    name where the rule writes an open type as its value (X.697 41, X.693 9.12, RFC 3641 3.12)."""
    for rule in _OF_OCTETS:
        data = encode(kind, value, rule)
        assert decode(kind, data, rule) == value, rule
        assert transcode(kind, data, rule, "der") == encode(kind, value, "der"), rule
    for rule in _OF_VALUES:
        assert "10.19" in _refusal(encode, kind, value, rule), rule
    assert "table selects none" in _refusal(encode_gser, kind, value)


def test_what_no_row_tells_stays_the_octets_it_arrived_in():
    """10.18, 10.19 and a set with a marker: no such row; the component not there, by itself, with what it is in, or for
    another alternative; an object that leaves the type out; several, whose types are not one."""
    types = _types("""SX KLT ::= {a | b, ...}
KLO ::= CLASS { &id INTEGER UNIQUE, &n INTEGER, &Type OPTIONAL }
O KLO ::= {{&id 1, &n 7, &Type INTEGER (0..9)} | {&id 2, &n 7, &Type INTEGER (0..9)} | {&id 3, &n 8}
  | {&id 4, &n 9, &Type INTEGER} | {&id 5, &n 9, &Type BOOLEAN}}
A ::= SEQUENCE { id KLT.&id ({SX}), v KLT.&Type ({SX}{@id}) }
B ::= KLT.&Type
D ::= SEQUENCE OF KLT.&Type ({S})
F ::= SEQUENCE { id KLT.&id ({S}) OPTIONAL, v KLT.&Type ({S}{@id}) }
G ::= SEQUENCE { h SEQUENCE { id KLT.&id ({S}) } OPTIONAL, v KLT.&Type ({S}{@h.id}) }
H ::= SEQUENCE { c CHOICE { id KLT.&id ({S}), n INTEGER }, v KLT.&Type ({S}{@c.id}) }
I ::= SEQUENCE { id KLO.&id ({O}), v KLO.&Type ({O}{@id}) }
J ::= SEQUENCE { n KLO.&n ({O}), v KLO.&Type ({O}{@n}) }
""")
    for name, value in (
        ("A", {"id": 9, "v": FIVE}),
        ("B", FIVE),
        ("D", [FIVE, b"\x01\x01\xff"]),
        ("F", {"v": FIVE}),
        ("G", {"v": FIVE}),
        ("H", {"c": ("n", 1), "v": FIVE}),
        ("I", {"id": 3, "v": FIVE}),
        ("J", {"n": 9, "v": FIVE}),
    ):
        _stays(types[name], value)
    # and it is told as soon as it is known: the same types, with a row, or with rows that have one type
    for name, value in (
        ("A", {"id": 1}), ("F", {"id": 1}), ("G", {"h": {"id": 1}}), ("H", {"c": ("id", 1)}), ("I", {"id": 2}), ("J", {"n": 7})
    ):  # fmt: skip
        _holds(types[name], {**value, "v": C(5)}, {"v.resolved": 5})


#: Two types that a component's value may have from two objects, and a value of the one that they are, or None where they
#: are two: each of the same parts under the same tags and constraints, whatever it is called and whatever leads back to
#: itself. The name of a list's items is one of its parts, since XML has it.
_OF_TWO_OBJECTS = (
    ("T", "T", {"k": 6, "v": C(True)}),
    ("Rec", "Rec", {"r": {}}),
    ("Rec", "SEQUENCE { r Rec OPTIONAL }", {"r": {"r": {}}}),
    ("Rec", "Cer", {"r": {"r": {}}}),
    ("Rec", "Twice", {"r": {"r": {"r": {}}}}),
    ("SEQUENCE OF Rec", "SEQUENCE OF Rec", [{}, {"r": {}}]),
    ("[5] Rec", "[5] Rec", {}),
    ("Tagged", "[5] Rec", {"r": {}}),
    ("OCTET STRING (CONTAINING Rec)", "OCTET STRING (CONTAINING Rec)", C({})),
    ("Pair", "SEQUENCE { x INTEGER, y BOOLEAN DEFAULT TRUE }", {"x": 5, "y": False}),
    ("INTEGER", "Num", 77),
    ("INTEGER (0..7)", "Small", 5),
    (
        "SEQUENCE { x REAL DEFAULT NOT-A-NUMBER }",
        "SEQUENCE { x REAL DEFAULT NOT-A-NUMBER }",
        {"x": float("inf")},
    ),
    (
        "SEQUENCE { i KLT.&id ({S}), v KLT.&Type ({S}{@i}) }",
        "SEQUENCE { i KLT.&id ({S}), v KLT.&Type ({S}{@i}) }",
        {"i": 2, "v": C(True)},
    ),
    ("Five", "[5] EXPLICIT Body", {"f": {"f": {}}}),
    ("KLT.&Type (SEQUENCE { x INTEGER })", "KLT.&Type (SEQUENCE { x Num })", C({"x": 1})),
    ("INTEGER (S.&id)", "INTEGER (Like.&id)", 2),
    ("SEQUENCE OF n Num", "SEQUENCE OF n INTEGER", [1, 2]),
    ("Rec", "Third", None),
    ("INTEGER", "INTEGER (0..7)", None),
    ("Pair", "[5] Pair", None),
    ("[5] EXPLICIT Rec", "[5] IMPLICIT Rec", None),
    ("SEQUENCE OF Num", "SEQUENCE OF INTEGER", None),
    ("SEQUENCE OF n Num", "SEQUENCE OF m Num", None),
    ("SEQUENCE OF n Nil", "SEQUENCE OF n NULL", None),
    ("SEQUENCE OF Num", "SET OF Num", None),
    ("SEQUENCE { x INTEGER }", "SEQUENCE { y INTEGER }", None),
    ("SEQUENCE { x INTEGER }", "SEQUENCE { x INTEGER, ... }", None),
    ("SEQUENCE { x INTEGER DEFAULT 5 }", "SEQUENCE { x INTEGER DEFAULT 6 }", None),
    ("SEQUENCE { x REAL DEFAULT 0 }", "SEQUENCE { x REAL DEFAULT -0 }", None),
    (
        "SEQUENCE { i KLT.&id ({S}), v KLT.&Type ({S}{@i}) }",
        "SEQUENCE { i KLT.&id ({S}), v KLT.&Type ({S}) }",
        None,
    ),
    ("ENUMERATED { m, n }", "ENUMERATED { n, m }", None),
    ("SEQUENCE { s Some DEFAULT {a 1} }", "SEQUENCE { s Some DEFAULT {b 1} }", None),
    ("KLT.&Type (INTEGER)", "KLT.&Type (BOOLEAN)", None),
    ("KLT.&Type (INTEGER)", "KLT.&Type (Num)", None),
    ("INTEGER (S.&id)", "INTEGER (Other.&id)", None),
    (
        "SEQUENCE { i KLT.&id ({Like}), v KLT.&Type ({Like}{@i}) }",
        "SEQUENCE { i KLT.&id ({Named}), v KLT.&Type ({Named}{@i}) }",
        None,
    ),
)


def test_objects_that_agree_on_a_type_tell_it_whatever_it_is_called():
    """X.682 10.19: where a component selects several objects, a value is of a type that one of them has. It leaves no
    doubt where that is one type, and says nothing of the value where they are two."""
    for one, other, value in _OF_TWO_OBJECTS:
        lines = (
            "KLK ::= CLASS { &k INTEGER, &n INTEGER, &Type }\n",
            f"R KLK ::= {{ {{&k 5, &n 1, &Type {one}}} | {{&k 5, &n 2, &Type {other}}} | {{&k 6, &n 1, &Type BOOLEAN}} }}\n",
            "T ::= SEQUENCE { k KLK.&k ({R}), v KLK.&Type ({R}{@k}) OPTIONAL }\n",
            "Rec ::= SEQUENCE { r Rec OPTIONAL }\nCer ::= SEQUENCE { r Cer OPTIONAL }\nTagged ::= [5] Rec\n"
            "Twice ::= SEQUENCE { r SEQUENCE { r Twice OPTIONAL } OPTIONAL }\n"
            "Third ::= SEQUENCE { r SEQUENCE { r SEQUENCE { r Third } OPTIONAL } OPTIONAL }\n"
            "Pair ::= SEQUENCE { x INTEGER, y BOOLEAN DEFAULT TRUE }\nNum ::= INTEGER\nSmall ::= INTEGER (0..7)\n"
            "Nil ::= NULL\n"
            "Five ::= [5] EXPLICIT SEQUENCE { f [6] IMPLICIT Five OPTIONAL }\n"
            "Body ::= SEQUENCE { f [6] EXPLICIT Body OPTIONAL }\n"
            "Some ::= SEQUENCE { a INTEGER OPTIONAL, b INTEGER OPTIONAL }\n"
            "Like KLT ::= {{&id 1, &Type INTEGER} | {&id 2, &Type BOOLEAN} | {&id 3, &Type NULL}}\n"
            "Named KLT ::= {{&id 1, &Type Num} | {&id 2, &Type BOOLEAN} | {&id 3, &Type NULL}}\n"
            "Other KLT ::= {{&id 1, &Type INTEGER} | {&id 4, &Type BOOLEAN}}\n",
        )
        given = {"k": 5, "v": C(value)}
        for order in itertools.permutations(lines):
            kind = _types("".join(order))["T"]
            if value is None:
                _stays(kind, {"k": 5, "v": FIVE})
                assert "no single row" in _refusal(encode, kind, given, "der"), (one, other, order)
            else:
                rules = RULES if order == lines else ("der", "aper")
                _holds(kind, given, rules=rules, whole=not isinstance(value, Contained))
                assert violations(kind, given) == [], (one, other, order)


def test_a_type_is_one_with_the_same_type_of_another_module():
    """Where a type is written says nothing of what it is: two objects have one, of which one takes it from the module
    that defines it and the other has it in full."""
    lib = """Lib DEFINITIONS AUTOMATIC TAGS ::= BEGIN
Num ::= INTEGER
List ::= SEQUENCE OF Num
Several ::= SET OF Num
Text ::= OCTET STRING (CONTAINING Num)
Rec ::= SEQUENCE { n Num, r Rec OPTIONAL }
END"""
    for one, other, value in (
        ("SEQUENCE OF Num", "List", [1, 2]),
        ("SEQUENCE OF Num", "SEQUENCE OF Lib.Num", [1, 2]),
        ("SET OF Num", "Several", [1, 2]),
        ("OCTET STRING (CONTAINING Num)", "Text", C(5)),
        ("SEQUENCE { n Num, r Rec OPTIONAL }", "Rec", {"n": 1, "r": {"n": 2}}),
    ):
        for first, second in ((one, other), (other, one)):
            text = f"""M DEFINITIONS AUTOMATIC TAGS ::= BEGIN
IMPORTS Num, List, Several, Text, Rec FROM Lib;
KLK ::= CLASS {{ &k INTEGER, &n INTEGER, &Type }}
R KLK ::= {{{{&k 5, &n 1, &Type {first}}} | {{&k 5, &n 2, &Type {second}}}}}
T ::= SEQUENCE {{ k KLK.&k ({{R}}), v KLK.&Type ({{R}}{{@k}}) }}
END"""
            made = lower_modules(
                {name: parse_module(t, name) for name, t in (("Lib", lib), ("M", text))}
            )
            kind = made["M"].module.types["T"]
            _holds(kind, {"k": 5, "v": C(value)}, whole=not isinstance(value, Contained))


def test_a_table_keeps_what_it_said_of_two_types_and_not_of_their_identities():
    """A copy of a table has what that has worked out, and types of its own, of which one may have the identity that one
    of the others had."""
    table = (
        _types("""T ::= SEQUENCE { k KLK.&k ({R}), v KLK.&Type ({R}{@k}) }
KLK ::= CLASS { &k INTEGER, &n INTEGER, &Type }
R KLK ::= {{&k 5, &n 1, &Type SEQUENCE { n INTEGER }} | {&k 5, &n 2, &Type SEQUENCE { n INTEGER }}
  | {&k 5, &n 3, &Type SET { n INTEGER }}}""")["T"]
        .components[1]
        .type.table
    )
    assert [
        len(table.types(rows, "&Type")) for rows in (table.rows, table.rows[:2], table.rows)
    ] == [2, 1, 2]
    for made in (table, copy.copy(table), copy.deepcopy(table), pickle.loads(pickle.dumps(table))):
        one, same, other = (row["&Type"] for row in made.rows)
        made.__dict__["_one"][id(one), id(other)] = one, same, True
        made.__dict__["_one"][id(same), id(other)] = one, other, True
        assert (
            made.is_one(one, same) and not made.is_one(one, other) and not made.is_one(same, other)
        )
        assert (
            len(made.one_type(made.rows[:2], "&Type")) == 2
            and made.one_type(made.rows, "&Type") == ()
        )


#: As in `_OF_TWO_OBJECTS`, of one type to every rule but JSON's, which its encoding instructions make two.
_INSTRUCTED = (
    ("Hex", "Base", b"\1\2"),
    ("SEQUENCE { a Hex }", "SEQUENCE { a Base }", {"a": b"\1\2"}),
    ("SEQUENCE { a Hex }", 'SEQUENCE { a [JER: NAME AS "b"] Hex }', {"a": b"\1\2"}),
    ("SEQUENCE OF Hex", "SEQUENCE OF [JER: BASE64] Hex", [b"\1"]),
    ("[JER: ARRAY] SEQUENCE { a Hex }", "SEQUENCE { a Hex }", {"a": b"\1"}),
)


def test_a_type_that_its_objects_give_other_instructions_has_no_json():
    """X.697 13.3.3: the instructions of the type that a table or a type constraint has are those its value is encoded
    by. Where they are not one set nothing says which its text goes by, to who writes it or to who reads it."""
    head = """KLK ::= CLASS { &k INTEGER, &n INTEGER, &Type }
R KLK ::= { {&k 5, &n 1, &Type %s} | {&k 5, &n 2, &Type %s} }
T ::= SEQUENCE { k KLK.&k ({R}), v KLK.&Type ({R}{@k}) }
U ::= SEQUENCE { v KLK.&Type (%s) (%s) }
Hex ::= OCTET STRING
Base ::= [JER: BASE64] OCTET STRING"""
    others = tuple(rule for rule in RULES if "jer" not in rule)
    for one, other, value in _INSTRUCTED:
        types = _types(head % (one, other, one, other))
        for name, given in (("T", {"k": 5, "v": C(value)}), ("U", {"v": C(value)})):
            kind = types[name]
            _holds(kind, given, {"v.resolved": value}, others)
            for rule in ("jer", "cjer"):
                assert "13.3.3" in _refusal(encode, kind, given, rule), (one, name)
                for of in (one, other):  # the text that the one or the other would have
                    text = encode(_types(head % (of, of, of, of))[name], given, rule)
                    assert "13.3.3" in _refusal(decode, kind, text, rule), (text, name)
        for of in (one, other):
            for name, given in (("T", {"k": 5, "v": C(value)}), ("U", {"v": C(value)})):
                _holds(_types(head % (of, of, of, of))[name], given, {"v.resolved": value})
    # and so where the caller of the codec gives them
    types = _types(head % ("SEQUENCE { a Hex }", "SEQUENCE { a OCTET STRING }", "Hex", "Hex"))
    kind, given = types["T"], {"k": 5, "v": C({"a": b"\1\2"})}
    assert encode_jer(kind, given) == b'{"k":5,"v":{"a":"0102"}}'
    rows = resolve(kind.components[1].type).table.rows
    for named in (rows[:1], rows[1:], rows):
        instructions = JerInstructions()
        for row in named:
            instructions.assign(row["&Type"].components[0], Name("b"))
        if len(named) == 2:
            text = encode_jer(kind, given, instructions=instructions)
            assert text == b'{"k":5,"v":{"b":"0102"}}'
            assert decode_jer(text, kind, instructions=instructions)["v.resolved"] == {"a": b"\1\2"}
        else:
            said = _refusal(encode_jer, kind, given, instructions=instructions)
            assert "13.3.3" in said, said


def test_what_is_told_in_a_list_is_read_beside_what_is_not():
    """A list has an open type that a component tells and one that none does, and items that are no encoding of what they
    are to hold: those stay octets, and the rest is a value for the next rule."""
    types = _types("""A ::= SEQUENCE { id KLT.&id ({S}), l SEQUENCE OF CHOICE { x KLT.&Type ({S}{@id}), y KLT.&Type } }
B ::= SEQUENCE { id KLT.&id ({S}), l SEQUENCE OF KLT.&Type ({S}{@id}), o SEQUENCE OF BIT STRING (CONTAINING IA5String),
  p SET OF OCTET STRING (CONTAINING INTEGER) }""")
    for rule in _OF_OCTETS:
        value = {"id": 1, "l": [("x", C(5)), ("y", FIVE)]}
        back = decode(types["A"], encode(types["A"], value, rule), rule)
        assert back["l.resolved"] == [("x", 5), ("y", FIVE)], (rule, back)
        assert as_contained(types["A"], back, carrier(rule)) == value, (rule, back)
    for rule in ("der", "coer", "uper", "aper"):
        kind, own = types["B"], carrier(rule)
        good = as_octets(kind, {"id": 1, "l": [C(5)], "o": [C("ab")], "p": [C(7)]}, own)
        bad = {
            "l": b"\x01\x01\xff" if rule == "der" else b"\x07\xff\xff",
            "o": BitString(b"\xff", 0),
            "p": b"\xff",
        }
        value = {"id": 1, **{name: [bad[name], *good[name]] for name in bad}}
        back = decode(kind, encode(kind, value, rule), rule)
        assert not any(name.endswith(".resolved") for name in back), (rule, back)
        given = as_contained(kind, back, own)
        assert given == {
            "id": 1, "l": [bad["l"], C(5)], "o": [bad["o"], C("ab")], "p": [bad["p"], C(7)]
        }, (rule, given)  # fmt: skip
        assert encode(kind, given, rule) == encode(kind, back, rule), rule


def test_a_part_by_itself_has_nothing_around_it_to_tell_its_types():
    """A component's type taken alone (10.10): an open type in it that one beside it tells is octets, in a list, in a
    CHOICE, further in and in a string, and a decoder of a rule that has its value has no type to read that as."""
    types = _types("""A ::= SEQUENCE { id KLT.&id ({S}), v KLT.&Type ({S}{@id}), l SEQUENCE OF KLT.&Type ({S}{@id}),
  c CHOICE { v KLT.&Type ({S}{@id}), n NULL }, h SEQUENCE { v KLT.&Type ({S}{@id}) },
  o OCTET STRING (CONTAINING KLT.&Type ({S}{@id})), p BIT STRING (CONTAINING SEQUENCE { v KLT.&Type ({S}{@..id}) }),
  x SEQUENCE { h SEQUENCE { v KLT.&Type ({S}{@id}) } }, d SEQUENCE { v KLT.&Type ({S}{@id}) DEFAULT INTEGER : 5 } }""")
    part = {comp.name: comp.type for comp in resolve(types["A"]).components}
    part["further in"] = resolve(part["x"]).components[0].type
    for name, value, json, xml, gser in (
        ("v", FIVE, b"5", b"<OPEN_TYPE><INTEGER>5</INTEGER></OPEN_TYPE>", b"INTEGER:5"),
        ("l", [FIVE], b"[5]", b"<SEQUENCE_OF><OPEN_TYPE><INTEGER>5</INTEGER></OPEN_TYPE></SEQUENCE_OF>", b"{ INTEGER:5 }"),
        ("c", ("v", FIVE), b'{"v":5}', b"<CHOICE><v><INTEGER>5</INTEGER></v></CHOICE>", b"v:INTEGER:5"),
        ("h", {"v": FIVE}, b'{"v":5}', b"<SEQUENCE><v><INTEGER>5</INTEGER></v></SEQUENCE>", b"{ v INTEGER:5 }"),
        ("further in", {"v": FIVE}, b'{"v":5}', b"<SEQUENCE><v><INTEGER>5</INTEGER></v></SEQUENCE>", b"{ v INTEGER:5 }"),
    ):  # fmt: skip
        _stays(part[name], value)
        for rule, text in (("jer", json), ("cjer", json), ("xer", xml), ("cxer", xml)):
            words = _refusal(decode, part[name], text, rule)
            assert "10.19" in words, (name, rule, words)
        words = _refusal(decode_gser, gser, part[name])
        assert "table selects no type" in words and "10.19" in words, (name, words)
    for name, value, json in (
        ("o", C(FIVE), b'{"containing":5}'), ("p", C({"v": FIVE}), b'{"containing":{"v":5}}')
    ):  # fmt: skip
        for rule in _OF_OCTETS:
            back = decode(part[name], encode(part[name], value, rule), rule)
            assert back == as_octets(part[name], value, carrier("der" if rule == "xer" else rule))
            assert as_contained(part[name], back, carrier(rule)) == value, (name, rule, back)
        for rule in ("jer", "cjer"):
            assert "10.19" in _refusal(decode, part[name], json, rule), (name, rule)
    for rule in RULES:  # and a value has no type to be written by
        assert "10.19" in _refusal(encode, part["v"], C(5), rule), rule
        assert "10.19" in _refusal(encode, part["h"], {"v": C(5)}, rule), rule
    # DER's octets say by themselves that they are the DEFAULT's, and no other rule's do
    assert "equal to its DEFAULT" in _refusal(
        decode, part["d"], bytes.fromhex("3005a003020105"), "der"
    )
    assert decode(part["d"], bytes.fromhex("8003020105"), "coer") == {"v": FIVE}


def test_what_a_type_holds_is_asked_anew_once_a_type_that_it_names_is_there():
    """Types that name one another are built one after the other, and one is asked for a DEFAULT's encoding meanwhile. Of
    its own shape: `Box ::= SEQUENCE { n INTEGER, o Str OPTIONAL, c CHOICE { s Str, z NULL } OPTIONAL }` with
    `Str ::= OCTET STRING (CONTAINING Box)`."""
    whole = _types("Str ::= OCTET STRING (CONTAINING SEQUENCE { n INTEGER })")
    types: dict = {}
    string, number = Reference("Str", types), Primitive(Universal.INTEGER, "INTEGER")
    either = Choice((Component("s", string, 0, explicit=True), Component("z", number, 1)), "either")
    box = Sequence(
        (
            Component("n", number, 0),
            Component("o", string, 1, explicit=True, optional=True),
            Component("c", either, 2, explicit=True, optional=True),
        ),
        "Box",
    )
    for rule in RULES:
        encode(box, {"n": 1, "c": ("z", 1)}, rule)
    types["Str"] = dataclasses.replace(resolve(whole["Str"]), contains=box)
    value = {
        "n": 1,
        "o": C({"n": 2, "o": C({"n": 3})}),
        "c": ("s", C({"n": 4, "c": ("s", C({"n": 5}))})),
    }
    _holds(box, value)


# --- 11: a string whose octets are an encoding -----------------------------------------------------------------------


def test_what_a_string_contains_is_encoded_by_the_rules_the_string_is():
    """11.4, in a string of its own, in a list, in a CHOICE, within another string, and where what it contains is an open
    type a component around the string tells."""
    types = _types("""A ::= SEQUENCE { o OCTET STRING (CONTAINING INTEGER), b BIT STRING (CONTAINING INTEGER) }
B ::= SEQUENCE { id KLT.&id ({S}), o OCTET STRING (CONTAINING KLT.&Type ({S}{@id})) }
D ::= SEQUENCE { id KLT.&id ({S}), o BIT STRING (CONTAINING SEQUENCE { n INTEGER, v KLT.&Type ({S}{@..id}) }) }
E ::= SEQUENCE { o SEQUENCE OF OCTET STRING (CONTAINING SEQUENCE { v KLT.&Type ({S}{@.id}), id KLT.&id ({S}) }) }
F ::= OCTET STRING (CONTAINING SEQUENCE { a INTEGER, b BOOLEAN })
G ::= SEQUENCE OF BIT STRING (CONTAINING IA5String)
H ::= CHOICE { x OCTET STRING (CONTAINING H), y INTEGER }
I ::= SEQUENCE { id KLT.&id ({S}), o OCTET STRING (CONTAINING OCTET STRING (CONTAINING KLT.&Type ({S}{@id}))) }
J ::= SEQUENCE { c CHOICE { o OCTET STRING (CONTAINING BOOLEAN), p NULL }, ..., d OCTET STRING (CONTAINING J) OPTIONAL }
K ::= SEQUENCE { k Str, l List }
Str ::= OCTET STRING (CONTAINING SEQUENCE { n INTEGER, k Str OPTIONAL, l SEQUENCE OF Str OPTIONAL, c CHOICE { k Str, z NULL } OPTIONAL })
List ::= SEQUENCE OF CHOICE { s BIT STRING (CONTAINING INTEGER), l List, z NULL }
Rec ::= SEQUENCE OF OCTET STRING (CONTAINING SEQUENCE { r Rec OPTIONAL })
Alt ::= CHOICE { o OCTET STRING (CONTAINING SEQUENCE { a Alt }), z NULL }
""")
    inside = {
        "n": 1,
        "k": C({"n": 2}),
        "l": [C({"n": 3}), C({"n": 4, "l": []})],
        "c": ("k", C({"n": 5, "c": ("z", NULL)})),
    }
    for name, value, read in (
        ("A", {"o": C(5), "b": C(-1)}, {"o.resolved": 5, "b.resolved": -1}),
        ("B", {"id": 1, "o": C(C(5))}, {"o.resolved": 5}),
        ("D", {"id": 2, "o": C({"n": 9, "v": C(True)})}, None),
        ("E", {"o": [C({"v": C(5), "id": 1}), C({"v": C(True), "id": 2})]}, None),
        ("F", C({"a": 5, "b": True}), None),
        ("G", [C("ab"), C("")], None),
        ("H", ("x", C(("x", C(("y", 5))))), None),
        ("I", {"id": 1, "o": C(C(C(5)))}, None),
        ("J", {"c": ("o", C(True)), "d": C({"c": ("p", NULL)})}, None),
        (
            "K",
            {"k": C(inside), "l": [("s", C(5)), ("l", [("s", C(6)), ("l", []), ("z", NULL)])]},
            None,
        ),
        ("Rec", [C({"r": [C({}), C({"r": []})]}), C({})], None),
        ("Alt", ("o", C({"a": ("o", C({"a": ("z", NULL)}))})), None),
    ):
        _holds(types[name], value, read)
    # the octets themselves, by each rule: SEQUENCE { a 5, b TRUE } within the string's own length
    value = C({"a": 5, "b": True})
    shown = {rule: encode(types["F"], value, rule) for rule in RULES}
    assert {rule: data.hex() for rule, data in shown.items() if rule not in TEXT} == {
        "der": "0408" "3006800105" "8101ff", "coer": "03" "0105ff", "boer": "03" "0105ff",
        "uper": "03" "010580", "aper": "03" "010580", "buper": "03" "010580", "baper": "03" "010580",
    }  # fmt: skip
    assert shown["cjer"] == b'{"containing":{"a":5,"b":true}}'
    assert shown["cxer"] == b"<OCTET_STRING><SEQUENCE><a>5</a><b><true/></b></SEQUENCE></OCTET_STRING>"  # fmt: skip
    assert encode_gser(types["A"], {"o": C(5), "b": C(-1)}) == b"{ o '35'H, b '0010110100110001'B }"


def test_a_bit_string_that_ends_within_an_octet_contains_no_encoding():
    """11.4: an encoding is whole octets, and an INTEGER's is so under UNALIGNED PER too, the one rule with others
    (X.691 11.1.3.2). What has other bits in it is left as it is by the rules that have but the bits, for the checker to
    say so, and a rule that has the value in the string's place refuses it."""
    types = _types("""A ::= SEQUENCE { b BIT STRING (CONTAINING INTEGER), n INTEGER }
B ::= SEQUENCE { b BIT STRING (CONTAINING INTEGER ENCODED BY {2 1 1}), n INTEGER }
Sent ::= SEQUENCE { b BIT STRING, n INTEGER }""")
    value = {"b": BitString(b"\x02\x01\x50", 4), "n": 7}
    for rule in RULES:
        data = encode(types["Sent"], value, rule)
        for name in ("A", "B"):
            if name == "A" and rule in TEXT:
                words = _refusal(decode, types[name], data, rule)
                assert "whole octets" in words or "CXER writes what" in words, (rule, words)
                assert "it cannot end 4 bits into an octet" in _refusal(encode, types[name], value, rule)  # fmt: skip
                continue
            back = decode(types[name], data, rule)
            assert back == value and encode(types[name], back, rule) == data, (name, rule, back)
            assert as_contained(types[name], back, carrier(rule)) == value, (name, rule)
            (words,) = violations(types[name], back, carrier(rule))
            said = "holds whole octets (X.682 11.4)"
            if name == "A" and rule in ("uper", "buper"):
                said = "are not an encoding of the CONTAINING type: PER: truncated encoding"
            assert words.startswith(".b: ") and said in words, words


def bits_of(text: str) -> BitString:
    """The bit string of the bits that `text` has as `0` and `1`."""
    octets = int(text.ljust(-(-len(text) // 8) * 8, "0") or "0", 2).to_bytes(-(-len(text) // 8), "big")  # fmt: skip
    return BitString(octets, -len(text) % 8)


#: What a BIT STRING contains, and the bits of its encoding in UNALIGNED PER.
_IN_BITS = (
    ("INTEGER (0..7)", 5, "101"),
    ("BOOLEAN", False, "0"),
    ("SEQUENCE { a BOOLEAN, b INTEGER (0..1000) }", {"a": True, "b": 700}, "1" "1010111100"),
    ("IA5String", "ab", "00000010" "1100001" "1100010"),
    ("OCTET STRING", b"\xa5", "00000001" "10100101"),
    ("OCTET STRING (CONTAINING INTEGER (0..7))", C(5), "00000001" "10100000"),
    ("SEQUENCE { a BOOLEAN, s BIT STRING (CONTAINING INTEGER (0..7)) }", {"a": True, "s": C(5)}, "1" "00000011" "101"),
    ("NULL", NULL, ""),
    ("INTEGER (3)", 3, ""),
    ("SEQUENCE { a NULL, s SEQUENCE { b INTEGER (3) } }", {"a": NULL, "s": {"b": 3}}, ""),
)  # fmt: skip


def test_a_bit_string_contains_no_padding_of_unaligned_per():
    """X.691 11.1.3.2: in a BIT STRING an encoding of UNALIGNED PER is not padded to an octet, and one of no bits is a
    single 0 bit, where an OCTET STRING has the octets of 11.1.3.1 and ALIGNED PER pads in both (11.1.4). A string with
    a bit more or less holds no encoding of the type, by either form of PER: 11.1.3.2 leaves its sender no choice."""
    for text, value, fields in _IN_BITS:
        bits = fields or "0"
        types = _types(
            f"T ::= {text}\nA ::= SEQUENCE {{ b BIT STRING (CONTAINING T), n INTEGER (0..3) }}\n"
            "Sent ::= SEQUENCE { b BIT STRING, n INTEGER (0..3) }\n"
            f"By ::= SEQUENCE {{ b BIT STRING (CONTAINING T ENCODED BY {{2 1 3 1 1}}),\n"
            " o OCTET STRING (CONTAINING T ENCODED BY {2 1 3 0 1}) }"
        )
        kind, given = types["A"], {"b": C(value), "n": 2}
        octets = _holds(kind, given)
        for rule in ("uper", "buper"):  # what follows the string begins at the next bit
            assert octets[rule] == bits_of(f"{len(bits):08b}{bits}10").octets, (text, rule)
            assert decode(kind, octets[rule], rule)["b"] == bits_of(bits), (text, rule)
            assert not violations(kind, decode(kind, octets[rule], rule), carrier(rule)), text
        for rule in ("aper", "baper"):
            whole = BitString(encode(types["T"], value, "aper"), 0)
            assert decode(kind, octets[rule], rule)["b"] == whole, (text, rule)
        # with ENCODED BY that is what the string has by every rule around it, and an OCTET STRING has whole octets
        given = {"b": C(value), "o": C(value)}
        _holds(types["By"], given)
        for rule in RULES:
            back = decode(types["By"], encode(types["By"], given, rule), rule)
            assert back["b"] == bits_of(bits), (text, rule, back)
            assert back["o"] == encode(types["T"], value, "uper"), (text, rule, back)
        # a bit more, whole octets and a bit less; and a bit that is set where the encoding has none
        short, more = (
            "PER: truncated encoding",
            "PER 11.1.3.2: the encoding that a bit string contains",
        )
        others = {bits + "0": more, bits.ljust(-(-len(bits) // 8) * 8, "0"): more}
        others |= {bits[:-1]: short} if fields else {"": more, "1": more}
        others.pop(bits, None)
        for other, said in others.items():
            given = {"b": bits_of(other), "n": 2}
            for rule in ("uper", "buper"):
                data = encode(types["Sent"], given, rule)
                back = decode(kind, data, rule)
                assert back == given and encode(kind, back, rule) == data, (text, other, back)
                (words,) = violations(kind, back, carrier(rule))
                assert f"not an encoding of the CONTAINING type: {said}" in words, (
                    text,
                    other,
                    words,
                )


def test_a_bit_string_that_contains_unaligned_per_is_bits_in_its_type_too():
    """Whether such a string is at its DEFAULT (X.691 19.5), what a rule of text writes for it under ENCODED BY, and what
    a sender of BASIC-PER may choose in it."""
    types = _types("""D ::= SEQUENCE { d BIT STRING (CONTAINING INTEGER (0..7)) DEFAULT '101'B }
T ::= BIT STRING (CONTAINING INTEGER (0..7) ENCODED BY {2 1 3 1 1})
L ::= SEQUENCE { b BIT STRING (CONTAINING SEQUENCE { l SEQUENCE OF BOOLEAN DEFAULT {TRUE} }) }""")
    shown = {
        rule: encode(types["D"], {"d": C(5)}, rule).hex() for rule in RULES if rule not in TEXT
    }
    assert shown == {
        "der": "3006" "800400020105", "coer": "80" "020005", "boer": "80" "020005",
        "uper": "00", "aper": "80" "08a0", "buper": "00", "baper": "80" "08a0",
    }  # fmt: skip
    shown = {
        rule: encode(types["T"], C(5), rule) for rule in ("der", "coer", "aper", "cjer", "cxer")
    }
    assert shown == {
        "der": b"\x03\x02\x05\xa0", "coer": b"\x02\x05\xa0", "aper": b"\x03\xa0",
        "cjer": b'{"value":"A0","length":3}', "cxer": b"<BIT_STRING>101</BIT_STRING>",
    }  # fmt: skip
    assert encode_gser(types["T"], C(5)) == b"'101'B"
    sent = bits_of("1000000011")  # a component that is there, one element, and that TRUE
    data = encode(types["L"], {"b": sent}, "uper")
    assert decode(types["L"], data, "buper") == {"b": sent, "b.resolved": {"l": [True]}}
    assert decode(types["L"], data, "uper") == {"b": sent}


#: The encoding rules by the object identifiers their own standards give them, and what `tool` calls each.
_NAMED = {
    "der": (2, 1, 2, 1), "ber": (2, 1, 1), "baper": (2, 1, 3, 0, 0), "buper": (2, 1, 3, 0, 1), "aper": (2, 1, 3, 1, 0),
    "uper": (2, 1, 3, 1, 1), "xer": (2, 1, 5, 0), "cxer": (2, 1, 5, 1), "boer": (2, 1, 6, 0), "coer": (2, 1, 6, 1),
    "jer": (2, 1, 7), "gser": (1, 2, 36, 79672281, 0, 0),
}  # fmt: skip


def test_encoded_by_names_the_rules_whatever_the_string_is_encoded_with():
    """11.6: the octets are those the named rules give the value by itself, under every rule around them; an open type in
    it is told by a component around the string all the same, and so is one in a string that it has in it."""
    inner = _types("N ::= SEQUENCE { a INTEGER, b BOOLEAN }")["N"]
    value = {"a": 5, "b": True}
    for named, oid in _NAMED.items():
        by = " ".join(map(str, oid))
        types = _types(
            f"A ::= SEQUENCE {{ o OCTET STRING (CONTAINING SEQUENCE {{ a INTEGER, b BOOLEAN }} ENCODED BY {{{by}}}) }}\n"
            "B ::= SEQUENCE { id KLT.&id ({S}), o BIT STRING (CONTAINING SEQUENCE { v KLT.&Type ({S}{@..id}),"
            f" p OCTET STRING (CONTAINING SEQUENCE {{ v KLT.&Type ({{S}}{{@...id}}) }} ENCODED BY {{{by}}}),"
            f" q BIT STRING (CONTAINING KLT.&Type ({{S}}{{@..id}})) }} ENCODED BY {{{by}}}) }}"
        )
        octets = (
            encode_gser(inner, value)
            if named == "gser"
            else encode(inner, value, "der" if named == "ber" else named)
        )
        for rule in RULES:
            data = encode(types["A"], {"o": C(value)}, rule)
            back = decode(types["A"], data, rule)
            assert back == {"o": octets, "o.resolved": value}, (named, rule, back)
            assert encode(types["A"], back, rule) == data, (named, rule)
        _holds(types["B"], {"id": 1, "o": C({"v": C(5), "p": C({"v": C(6)}), "q": C(C(7))})})


def test_one_text_in_a_string_is_written_by_another_and_holds_ders_octets_in_its_value():
    """11.6 of a string in a string, each by its own of the rules of text, of octets and of a peer's choice: and what is
    given as octets for an open type in such a text is DER's, as in any value of that rule."""
    for outer, inner in ((o, i) for o in _NAMED for i in ("xer", "jer", "gser", "uper") if o != i):
        by = [" ".join(map(str, _NAMED[name])) for name in (outer, inner)]
        kind = _types(
            "A ::= SEQUENCE { id KLT.&id ({S}), o OCTET STRING (CONTAINING SEQUENCE { p OCTET STRING (CONTAINING"
            f" SEQUENCE {{ v KLT.&Type ({{S}}{{@...id}}) }} ENCODED BY {{{by[1]}}}) }} ENCODED BY {{{by[0]}}}) }}"
        )["A"]
        _holds(kind, {"id": 2, "o": C({"p": C({"v": C(True)})})}, rules=("der", "coer", "cjer"))
        if inner in ("jer", "gser"):  # XER has the digits of octets, too (X.693 8.5)
            for rule in RULES:
                given = {"id": 1, "o": C({"p": C({"v": FIVE})})}
                told = {"id": 1, "o": C({"p": C({"v": C(5)})})}
                assert encode(kind, given, rule) == encode(kind, told, rule), (outer, inner, rule)


def test_a_text_in_a_string_is_held_to_its_rule_once_its_types_are_told():
    """CXER in a string (11.6) with an open type told by a component out of it: another spelling of the value leaves the
    octets, for the checker to say where it is another; and what its reader compares at the end is the value with that
    type."""
    kind = _types(
        "A ::= SEQUENCE { id KLT.&id ({S}), o OCTET STRING (CONTAINING SEQUENCE { v KLT.&Type ({S}{@..id}),"
        " n INTEGER DEFAULT 5, s SET OF INTEGER } ENCODED BY {2 1 5 1}) }"
    )["A"]
    good = b"<SEQUENCE><v><INTEGER>5</INTEGER></v><n>5</n><s><INTEGER>1</INTEGER><INTEGER>2</INTEGER></s></SEQUENCE>"
    for text, words in (
        (good, None),
        (good.replace(b"><v", b"> <v"), "'<SEQUENCE> <v>"),
        (good.replace(b"<n>5</n>", b""), "'NTEGER></v><s>"),
        (good.replace(b"1<", b"3<"), "'<s><INTEGER>3<"),
        (good.replace(b"<INTEGER>5</INTEGER>", b"020105"), "'SEQUENCE><v>020105<"),
    ):
        words = words and f"where the document has {words}"
        for rule in RULES:
            back = decode(kind, encode(kind, {"id": 1, "o": text}, rule), rule)
            assert back["o"] == text and ("o.resolved" in back) == (words is None), (rule, back)
            found = violations(kind, back, carrier(rule))
            assert (words is None and not found) or (len(found) == 1 and words in found[0]), found
    string, own = resolve(kind).components[1].type, rule_named(_NAMED["cxer"])
    held = []

    def read(of, octets):
        return own.read(of, octets)[0], lambda value: held.append(own.written(of, value))

    around = Enclosing(resolve(kind), {"id": 1})
    given = read_contents(string, good, around, own._replace(read=read))[0]
    assert held == [good] and given["v.resolved"] == 5, (held, given)


def test_a_string_keeps_what_its_sender_chose_where_the_named_rule_leaves_a_choice():
    """11.6: spaces and an order in JER, a length in BER. A reader takes them, and one who hands the value on by another
    rule changes none of them. CXER leaves its sender no choice: a component at its DEFAULT is there (X.693 9.5)."""
    parts, value = "SEQUENCE { a INTEGER, b BOOLEAN }", {"a": 5, "b": True}
    for named, octets in (
        ("jer", b'{ "b" : true, "a" : 5 }'),
        ("xer", b"<SEQUENCE> <a> 5 </a> <b><true/></b> </SEQUENCE>"),
        ("gser", b"{  a 5,  b TRUE }"),
        ("ber", bytes.fromhex("3080 800105 8101ff 0000")),
        ("boer", bytes.fromhex("020005 01")),
    ):
        by = " ".join(map(str, _NAMED[named]))
        kind = _types(
            f"A ::= SEQUENCE {{ o OCTET STRING (CONTAINING {parts} ENCODED BY {{{by}}}) }}"
        )["A"]
        for rule in RULES:
            data = encode(kind, {"o": octets}, rule)
            assert decode(kind, data, rule) == {"o": octets, "o.resolved": value}, (named, rule)
            for other in RULES:
                assert transcode(kind, data, rule, other) == encode(kind, {"o": octets}, other), (
                    named,
                    rule,
                    other,
                )
    kind = _types(
        "A ::= SEQUENCE { id KLT.&id ({S}), o OCTET STRING (CONTAINING SEQUENCE { v KLT.&Type ({S}{@..id}) DEFAULT"
        " INTEGER : 5, n INTEGER } ENCODED BY {2 1 5 1}) }"
    )["A"]
    for rule in RULES:
        back = decode(kind, encode(kind, {"id": 1, "o": C({"n": 7})}, rule), rule)
        assert back["o"] == b"<SEQUENCE><v><INTEGER>5</INTEGER></v><n>7</n></SEQUENCE>", (
            rule,
            back,
        )
        assert back["o.resolved"] == {"v": FIVE, "v.resolved": 5, "n": 7}, (rule, back)


def test_encoded_by_rules_bcir_has_not_leaves_the_octets():
    """CER, EXTENDED-XER, and an identifier that names no encoding rules: octets in, octets out, and a value for them is
    refused by name."""
    for oid in ("2 1 2 0", "2 1 5 2", "1 2 3"):
        kind = _types(f"A ::= SEQUENCE {{ o OCTET STRING (CONTAINING INTEGER ENCODED BY {{{oid}}}) }}")["A"]  # fmt: skip
        for rule in RULES:
            value = {"o": b"\x01\x02\x03"}
            assert decode(kind, encode(kind, value, rule), rule) == value, (oid, rule)
            words = _refusal(encode, kind, {"o": C(5)}, rule)
            assert "is no encoding rule of BCIR's" in words, (oid, rule, words)


def test_a_string_in_json_has_the_json_of_what_it_contains():
    """X.697 24 and 25: the member `containing`, which this rail writes; or digits, which are of the contained value's own
    JSON (X.682 11.4), under BASIC-JER alone. A final BASE64 instruction and a fixed size come before the member."""
    kind = _types("A ::= OCTET STRING (CONTAINING SEQUENCE { a INTEGER, b BOOLEAN })")["A"]
    five = as_octets(kind, C({"a": 5, "b": True}), carrier("jer"))
    inner = b'{"a":5,"b":true}'
    digits = b'"' + inner.hex().encode() + b'"'
    for text in (digits, digits.upper()):
        assert decode_jer(text, kind, rules=JerRules.BASIC) == five
        assert "CANONICAL-JER writes" in _refusal(decode_jer, text, kind)
    assert "no JER encoding of what the string contains" in _refusal(
        decode_jer, b'"0102"', kind, rules=JerRules.BASIC
    )
    in_base64 = JerInstructions().assign(resolve(kind), Base64())
    text = encode_jer(kind, C({"a": 5, "b": True}), instructions=in_base64)
    assert text == b'"' + base64.b64encode(inner) + b'"'
    assert decode_jer(text, kind, instructions=in_base64) == five
    for rules in JerRules:
        member = b'{"containing":' + inner + b"}"
        words = _refusal(decode_jer, member, kind, rules=rules, instructions=in_base64)
        assert "expected a JSON string (25.2)" in words

    bits = resolve(_types("A ::= BIT STRING (CONTAINING INTEGER)")["A"])
    assert encode_jer(bits, C(5)) == b'{"containing":5}'
    with_length = b'{"value":"35","length":8}'
    five = as_octets(bits, C(5), carrier("jer"))
    assert decode_jer(with_length, bits, rules=JerRules.BASIC) == five
    assert "CANONICAL-JER writes" in _refusal(decode_jer, with_length, bits)
    assert "whole octets" in _refusal(
        decode_jer, b'{"value":"34","length":7}', bits, rules=JerRules.BASIC
    )
    # 24.1 a) before b): no module has both constraints (X.682 11.3), and a type built by hand can
    fixed = dataclasses.replace(bits, constraint=Size(SingleValue(8)))
    assert encode_jer(fixed, C(5)) == b'"35"'
    assert "16 bits, and the effective size constraint is SIZE (8)" in _refusal(
        encode_jer, fixed, C(50)
    )
    for rules in JerRules:
        assert decode_jer(b'"35"', fixed, rules=rules) == five
        assert "24.3" in _refusal(decode_jer, b'{"containing":5}', fixed, rules=rules)


def test_what_a_string_contains_is_read_by_the_rule_it_was_written_by_and_written_by_the_next():
    """An open type nothing tells stays the octets it arrived in, within a string that is encoded anew all the same."""
    types = _types("""SX KLT ::= {a | b, ...}
A ::= SEQUENCE { id KLT.&id ({SX}), n OCTET STRING (CONTAINING SEQUENCE { k INTEGER, v KLT.&Type ({SX}{@..id}) }) }
B ::= OCTET STRING (CONTAINING KLT.&Type)
""")
    five = b"\x04\x02\x01\x05"  # an OCTET STRING of two octets
    for kind, value in (
        (types["A"], {"id": 9, "n": C({"k": 300, "v": five})}),
        (types["B"], C(five)),
    ):
        octets = {rule: encode(kind, value, rule) for rule in RULES if rule not in TEXT}
        assert len({data.hex() for data in octets.values()}) >= 2
        for source, data in octets.items():
            for target, other in octets.items():
                assert transcode(kind, data, source, target) == other, (source, target)


def test_a_string_whose_rule_is_named_keeps_its_octets_in_one_that_is_encoded_anew():
    """ENCODED BY names the rule of the inner string (X.682 11.6), and the outer one has none and so the rule it is
    itself written with (11.4). The inner string's own value was taken for its octets, in a component of a SEQUENCE:
    DER's `3010800e030c001f1f083230323030313032` of `A` had an encoding under no rule."""
    der = "ENCODED BY {2 1 1}"
    types = _types(f"""A ::= SEQUENCE {{ n OCTET STRING (CONTAINING BIT STRING (CONTAINING DATE {der})) }}
B ::= SEQUENCE {{ n OCTET STRING (CONTAINING Named) }}
Named ::= OCTET STRING (CONTAINING OCTET STRING (CONTAINING INTEGER {der}))
D ::= SEQUENCE {{ n OCTET STRING (CONTAINING SEQUENCE OF OCTET STRING (CONTAINING INTEGER {der})) }}
E ::= SEQUENCE {{ n SEQUENCE OF OCTET STRING (CONTAINING CHOICE {{ m OCTET STRING (CONTAINING INTEGER {der}) }}) }}
F ::= SEQUENCE {{ id KLT.&id ({{S}}), n OCTET STRING (CONTAINING CHOICE {{
  x OCTET STRING (CONTAINING KLT.&Type ({{S}}{{@id}}) {der}), y OCTET STRING (CONTAINING KLT.&Type ({{S}}{{@id}})) }}) }}
""")
    for name, value in (
        ("A", {"n": C(C("2020-01-02"))}),
        ("B", {"n": C(C(C(5)))}),
        ("D", {"n": C([C(5), C(300)])}),
        ("E", {"n": [C(("m", C(5))), C(("m", C(300)))]}),
        ("F", {"id": 1, "n": C(("x", C(C(300))))}),
        ("F", {"id": 2, "n": C(("y", C(C(True))))}),
    ):
        octets = _holds(types[name], value)
        if name != "F":  # DER's octets of 5, of 300 or of the day are there whatever is round them
            inner = b"\x1f\x1f\x0820200102" if name == "A" else b"\x02\x01\x05"
            assert all(inner in octets[rule] for rule in ("der", "coer", "aper")), (name, octets)


# --- X.680 51.6: an open type whose own constraint names the type ----------------------------------------------------

#: What the types of this part are written with.
_MORE = """
Num ::= INTEGER
Few ::= INTEGER (0..7)
Two ::= SEQUENCE { x INTEGER, y BOOLEAN OPTIONAL }
few KLT ::= {&id 4, &Type Few}
SX KLT ::= {a | b | few, ...}
SY KLT ::= {{&id 1, &Type INTEGER} | {&id 2, &Type BOOLEAN}}
"""

#: A type, a value of it, what a decoder says beside the value, and its encodings: DER, COER, unaligned PER and aligned
#: PER as octets, and CXER, CANONICAL-JER and GSER as text. Each is worked out by hand.
_NAMED_BY_A_CONSTRAINT = (
    (
        "SEQUENCE { a KLT.&Type (OCTET STRING), b INTEGER }",
        {"a": C(b"\x01\x02"), "b": 5}, {"a.resolved": b"\x01\x02"},
        "3009" "a004" "04020102" "810105", "03" "020102" "0105", "03" "020102" "0105", "03" "020102" "0105",
        "<SEQUENCE><a><OCTET_STRING>0102</OCTET_STRING></a><b>5</b></SEQUENCE>",
        '{"a":"0102","b":5}', "{ a '0102'H, b 5 }",
    ),
    (  # an encoding of its own, which begins with the bit for `y`: aligned, the 5 begins with its second octet
        "SEQUENCE { a KLT.&Type (Two), b INTEGER }",
        {"a": C({"x": 5}), "b": 5}, {"a.resolved": {"x": 5}},
        "300a" "a005" "3003800105" "810105", "03" "000105" "0105", "03" "008280" "0105", "03" "000105" "0105",
        "<SEQUENCE><a><Two><x>5</x></Two></a><b>5</b></SEQUENCE>",
        '{"a":{"x":5},"b":5}', "{ a { x 5 }, b 5 }",
    ),
    (
        "KLT.&Type (INTEGER (0..7))", C(5), None,
        "020105", "0105", "01" "a0", "01" "a0",
        "<OPEN_TYPE><INTEGER>5</INTEGER></OPEN_TYPE>", "5", "5",
    ),
    (
        "SEQUENCE OF KLT.&Type (Few)", [C(5), C(6)], None,
        "3006" "020105" "020106", "0102" "0105" "0106", "02" "01a0" "01c0", "02" "01a0" "01c0",
        "<SEQUENCE_OF><OPEN_TYPE><Few>5</Few></OPEN_TYPE><OPEN_TYPE><Few>6</Few></OPEN_TYPE></SEQUENCE_OF>",
        "[5,6]", "{ 5, 6 }",
    ),
    (
        "SEQUENCE { l SEQUENCE OF KLT.&Type (Few), n NULL }", {"l": [C(5), C(6)], "n": NULL}, {"l.resolved": [5, 6]},
        "300a" "a006" "020105" "020106" "8100", "0102" "0105" "0106", "02" "01a0" "01c0", "02" "01a0" "01c0",
        "<SEQUENCE><l><OPEN_TYPE><Few>5</Few></OPEN_TYPE><OPEN_TYPE><Few>6</Few></OPEN_TYPE></l><n/></SEQUENCE>",
        '{"l":[5,6],"n":null}', "{ l { 5, 6 }, n NULL }",
    ),
    (  # a bit for the alternative, and the seven that bring the open type to an octet where that is aligned
        "CHOICE { a KLT.&Type (Few), n NULL }", ("a", C(5)), None,
        "a003" "020105", "80" "0105", "00d000", "00" "01a0",
        "<CHOICE><a><Few>5</Few></a></CHOICE>", '{"a":5}', "a:5",
    ),
    (  # the type itself: a bit for `a` and an INTEGER of two octets around each, so that each is one bit further on
        "SEQUENCE { a KLT.&Type (T) OPTIONAL, b INTEGER }",
        {"a": C({"a": C({"b": 7}), "b": 6}), "b": 5}, None,
        "3011" "a00c" "300a" "a005" "3003810107" "810106" "810105",
        "80" "07" "80" "03" "000107" "0106" "0105", "83c0c020e0004180008280", "80" "07" "80" "03" "000107" "0106" "0105",
        "<SEQUENCE><a><T><a><T><b>7</b></T></a><b>6</b></T></a><b>5</b></SEQUENCE>",
        '{"a":{"a":{"b":7},"b":6},"b":5}', "{ a { a { b 7 }, b 6 }, b 5 }",
    ),
    (  # what a string contains is the whole encoding of an open type, which has a length under OER and PER
        "SEQUENCE { o OCTET STRING (CONTAINING KLT.&Type (Few)) }", {"o": C(C(5))}, None,
        "3005" "8003" "020105", "02" "0105", "02" "01a0", "02" "01a0",
        "<SEQUENCE><o><OPEN_TYPE><Few>5</Few></OPEN_TYPE></o></SEQUENCE>", '{"o":{"containing":5}}', "{ o '35'H }",
    ),
)  # fmt: skip


def test_a_constraint_that_names_a_type_tells_it_to_every_rule():
    """X.680 51.6.2: every value of the open type is one of that type, so that none has to be told beside it."""
    for body, value, read, *octets, xml, json, gser in _NAMED_BY_A_CONSTRAINT:
        kind = _types(f"T ::= {body}{_MORE}")["T"]
        made = _holds(kind, value, read)
        by_hand = dict(zip(("der", "coer", "uper", "aper"), map(bytes.fromhex, octets)))
        by_hand |= {"cxer": xml.encode(), "cjer": json.encode()}
        for rule, data in by_hand.items():
            assert made[rule] == data, (body, rule, made[rule])
        assert encode_gser(kind, value) == gser.encode(), body
        assert violations(kind, value) == [], body
        for rule in RULES:
            assert violations(kind, decode(kind, made[rule], rule), carrier(rule)) == [], rule


#: Constraints by which each value of the open type is an INTEGER, with what an element of it is called in XML; and ones
#: that leave its type open: to a later version, to several, to one that they do not name.
_ONE_TYPE = {
    "(INTEGER)": ("INTEGER",), "(Num)": ("Num",), "((INTEGER))": ("INTEGER",), "(INTEGER) (INTEGER)": ("INTEGER",),
    "(INTEGER | Num)": ("INTEGER", "Num"), "(Num ^ INTEGER)": ("Num", "INTEGER"), "(INTEGER EXCEPT Few)": ("INTEGER",),
    "(INTEGER) (ALL EXCEPT BOOLEAN)": ("INTEGER",), "(ALL EXCEPT BOOLEAN) (Num)": ("Num",),
    "(INTEGER) (INTEGER, ...)": ("INTEGER",), "(INTEGER, ...) (Num)": ("INTEGER", "Num"), "({S}) (INTEGER)": ("INTEGER",),
}  # fmt: skip
_NO_ONE_TYPE = (
    "", "({S})", "(INTEGER, ...)", "(INTEGER, ..., BOOLEAN)", "(INTEGER | BOOLEAN)", "(ALL EXCEPT BOOLEAN)",
    "(INTEGER | (ALL EXCEPT BOOLEAN))", "(INTEGER) (INTEGER (0..99))", "(INTEGER | Few)",
)  # fmt: skip


def test_a_constraint_names_a_type_where_every_value_is_of_that_one():
    """What a constraint says of a value is the checker's to say; which type a value has is told by it only where no value
    that it lets through can be of another, in this version or in a later one (X.680 50.4)."""
    for constraint, names in _ONE_TYPE.items():
        kind = _types(f"T ::= KLT.&Type {constraint}{_MORE}")["T"]
        _holds(kind, C(77))
        for name in names:
            text = f"<OPEN_TYPE><{name}>77</{name}></OPEN_TYPE>".encode()
            assert decode(kind, text, "xer") == b"\x02\x01\x4d", (constraint, name)
            if name == names[0]:
                assert encode(kind, C(77), "cxer") == text, constraint
        assert violations(kind, C(77)) == [], constraint
        words = violations(kind, C(True))[-1]
        assert "is outside the constraint" in words, (constraint, words)
    for constraint in _NO_ONE_TYPE:
        kind = _types(f"T ::= KLT.&Type {constraint}{_MORE}")["T"]
        _stays(kind, FIVE)
        for rule in RULES:
            assert "51.6" in _refusal(encode, kind, C(5), rule), (constraint, rule)
        assert "51.6" in _refusal(encode_gser, kind, C(5)), constraint
        assert violations(kind, FIVE) == [], constraint
        (words,) = violations(kind, C(5))
        assert "a Contained value needs a table or a constraint" in words, (constraint, words)
    # and of a constraint within an inner one, which is on the type outside, no decoder of the open type knows
    kind = _types(
        "T ::= Any (WITH COMPONENTS {v (INTEGER)})\nAny ::= SEQUENCE { v KLT.&Type, n NULL OPTIONAL }"
    )["T"]
    _stays(kind, {"v": FIVE})
    assert violations(kind, {"v": FIVE}) == [] != violations(kind, {"v": b"\x01\x01\xff"})


def test_a_table_tells_the_type_before_a_constraint_does():
    """The object that a component selects says which type the value has, INTEGER (0..7) here, of three bits in PER, where
    the constraint has INTEGER; the constraint's is the type where the table tells none: no such row, a component that is
    not there, rows of two types."""
    types = _types(f"""A ::= SEQUENCE {{ id KLT.&id ({{SX}}) OPTIONAL, v KLT.&Type ({{SX}}{{@id}}) (Num) }}
B ::= SEQUENCE {{ id KLT.&id ({{SX}}), v KLT.&Type ({{SX}}{{@id}}) (Num) DEFAULT Num : 5 }}
D ::= SEQUENCE {{ v KLT.&Type ({{SY}}) (Num) }}
{_MORE}""")
    for name, value, der, coer, aper, xml in (
        ("A", {"id": 4, "v": C(5)}, "3008" "800104" "a103020105", "80" "0104" "0105", "80" "0104" "01a0", "<Few>5</Few>"),
        ("A", {"id": 1, "v": C(5)}, "3008" "800101" "a103020105", "80" "0101" "020105", "80" "0101" "020105", "<INTEGER>5</INTEGER>"),
        ("A", {"id": 9, "v": C(5)}, "3008" "800109" "a103020105", "80" "0109" "020105", "80" "0109" "020105", "<Num>5</Num>"),
        ("A", {"v": C(5)}, "3005" "a103020105", "00" "020105", "00" "020105", "<Num>5</Num>"),
        ("B", {"id": 4, "v": C(6)}, "3008" "800104" "a103020106", "80" "0104" "0106", "80" "0104" "01c0", "<Few>6</Few>"),
        ("B", {"id": 9, "v": C(6)}, "3008" "800109" "a103020106", "80" "0109" "020106", "80" "0109" "020106", "<Num>6</Num>"),
        ("D", {"v": C(5)}, "3005" "a003020105", "020105", "020105", "<Num>5</Num>"),
    ):  # fmt: skip
        kind = types[name]
        made = _holds(kind, value, {"v.resolved": value["v"].value})
        for rule, data in (("der", der), ("coer", coer), ("aper", aper)):
            assert made[rule].hex() == data, (name, value, rule, made[rule].hex())
        assert f"<v>{xml}</v>".encode() in made["cxer"], (name, value, made["cxer"])
        found = violations(kind, value)
        assert len(found) == (name == "A" and "id" not in value), (name, value, found)  # 10.18
        for rule in RULES:  # its octets are by the type told, which is not the constraint's
            back = decode(kind, made[rule], rule)
            assert violations(kind, back, carrier(rule)) == found, (name, value, rule)
    for value in (
        {"id": 4},
        {"id": 9},
    ):  # the DEFAULT, by the type that is told of it in each place
        _holds(types["B"], value, {"v.resolved": 5}, CANONICAL, whole=False)
    # an encoder that has the value in its place has the type with it, whatever the constraint alone says
    (held,), flag = types["D"].components, _types("Flag ::= BOOLEAN\n" + _MORE)["Flag"]
    for told, given, contained in (
        (flag, b"\x01\x01\xff", C(True)),
        (None, FIVE, FIVE),
        (flag, FIVE, FIVE),
        (flag, C(True), C(True)),
    ):
        assert as_contained(held.type, Placed(given, told, BER), BER) == contained, (told, given)
    # a value of the row's type that is none of the constraint's, and one of the constraint's that no row has
    (words,) = violations(types["A"], {"id": 2, "v": C(True)})
    assert words == ".v: KLT&Type: the value is outside the constraint (Num)", words
    kind = _types(f"T ::= SEQUENCE {{ v KLT.&Type ({{SY}}) (OCTET STRING) }}{_MORE}")["T"]
    (words,) = violations(kind, {"v": C(b"")})
    assert "a value of none of the types its rows select" in words, words


def test_a_default_of_an_open_type_that_a_constraint_gives_a_type():
    """It is one value however it is given (X.680 25.12), so that a canonical rule leaves it out and refuses it where it
    is there, in the octets that this rule has for it, and a decoder reads it in them."""
    kind = _types(f"T ::= SEQUENCE {{ v KLT.&Type (Two) DEFAULT Two : {{x 5}}, n NULL }}{_MORE}")[
        "T"
    ]
    short, there = {"n": NULL}, {"v": C({"x": 5}), "n": NULL}
    for rule in RULES:
        data = encode(kind, short, rule)
        assert rule not in CANONICAL or encode(kind, there, rule) == data, rule
        back = decode(kind, data, rule)
        assert back["v.resolved"] == {"x": 5}, (rule, back)
        assert canonical(kind, back, carrier(rule)) == canonical(kind, there), rule
        assert violations(kind, back, carrier(rule)) == [], rule
    for rule, given in (
        ("der", "3009" "a005" "3003800105" "8100"), ("coer", "80" "03" "000105"), ("uper", "8180414000"),
        ("aper", "80" "03" "000105"), ("cjer", b'{"v":{"x":5},"n":null}'.hex()),
    ):  # fmt: skip
        data = bytes.fromhex(given)
        words = _refusal(decode, kind, data, rule)
        assert "DEFAULT" in words or "CANONICAL-JER writes" in words, (rule, words)
        assert decode(kind, data, BASIC[rule])["v.resolved"] == {"x": 5}, rule
    _holds(kind, {"v": C({"x": 5, "y": False}), "n": NULL}, {"v.resolved": {"x": 5, "y": False}})


def test_octets_that_are_none_of_the_type_that_a_constraint_names_are_no_message():
    """The type is known without the message. So the text rules, which have a value to read, refuse one that is none of
    it; by the others octets stay octets, as where a table tells the type, for the checker to say."""
    kind = _types(f"T ::= SEQUENCE {{ v KLT.&Type (Two) }}{_MORE}")["T"]
    for rule, text, words in (
        ("jer", b'{"v":5}', "a JSON object"),
        ("jer", b'{"v":{"x":true}}', "a JSON number"),
        ("xer", b"<SEQUENCE><v><Num>5</Num></v></SEQUENCE>", "is in <Two>, and this is <Num>"),
        ("xer", b"<SEQUENCE><v><Two><y><true/></y></Two></v></SEQUENCE>", "mandatory component 'x' is missing"),
    ):  # fmt: skip
        said = _refusal(decode, kind, text, rule)
        assert words in said, (text, said)
    said = _refusal(decode_gser, b"{ v { y TRUE } }", kind)
    assert "mandatory component 'x'" in said, said
    for rule in ("der", "coer", "uper", "aper"):
        value = {"v": FIVE if rule == "der" else b"\xff"}
        assert decode(kind, encode(kind, value, rule), rule) == value, rule
        said = "".join(violations(kind, value, carrier(rule)))
        assert "outside the constraint" in said, (rule, said)


# --- a DEFAULT with an open type or a string in it -------------------------------------------------------------------

_DEFAULTS = """OB ::= SEQUENCE { id KLT.&id ({S}), v KLT.&Type ({S}{@.id}), o INTEGER OPTIONAL }
A ::= SEQUENCE { d OB DEFAULT {id 1, v INTEGER : 5}, n INTEGER }
B ::= SEQUENCE { id KLT.&id ({S}), v KLT.&Type ({S}{@id}) DEFAULT INTEGER : 5 }
D ::= SEQUENCE { v KLT.&Type ({S}{@id}) DEFAULT INTEGER : 5, id KLT.&id ({S}) DEFAULT 1 }
E ::= SEQUENCE { id KLT.&id ({S}), l SEQUENCE OF KLT.&Type ({S}{@id}) DEFAULT {INTEGER : 5, INTEGER : 6} }
G ::= SEQUENCE { n INTEGER, ..., d OB DEFAULT {id 1, v INTEGER : 5}, m INTEGER }
H ::= SEQUENCE { c CHOICE { s OB, z NULL } DEFAULT s : {id 1, v INTEGER : 5}, n INTEGER }
I ::= SEQUENCE { id KLT.&id ({S}), c CHOICE { v KLT.&Type ({S}{@id}), z NULL } DEFAULT v : INTEGER : 5 }
J ::= SEQUENCE { o OCTET STRING (CONTAINING INTEGER) DEFAULT '0105'H, l SEQUENCE OF OCTET STRING (CONTAINING INTEGER) DEFAULT {'0105'H} }
"""


def test_a_default_with_an_open_type_in_it_is_a_value_and_no_rules_octets():
    """A component at its DEFAULT is left out by every canonical rule whatever octets the rule itself would have for it,
    and a component left out is read as the DEFAULT in the octets of the rule that is read."""
    types = _types(_DEFAULTS)
    for name, value, short in (
        ("A", {"n": 9, "d": {"id": 1, "v": C(5)}}, {"n": 9}),
        ("A", {"n": 9, "d": {"id": 1, "v": C(6)}}, None),
        ("A", {"n": 9, "d": {"id": 2, "v": C(True)}}, None),
        ("A", {"n": 9, "d": {"id": 1, "v": C(5), "o": 5}}, None),
        ("B", {"id": 1, "v": C(5)}, {"id": 1}),
        ("B", {"id": 1, "v": C(7)}, None),
        ("B", {"id": 2, "v": C(True)}, None),
        ("D", {"id": 1, "v": C(5)}, {}),
        ("D", {"v": C(8)}, None),
        ("D", {"id": 2, "v": C(False)}, None),
        ("E", {"id": 1, "l": [C(5), C(6)]}, {"id": 1}),
        ("E", {"id": 1, "l": [C(5), C(7)]}, None),
        ("G", {"n": 1, "m": 2, "d": {"id": 1, "v": C(5)}}, {"n": 1, "m": 2}),
        ("G", {"n": 1, "m": 2, "d": {"id": 2, "v": C(True)}}, None),
        ("H", {"n": 9, "c": ("s", {"id": 1, "v": C(5)})}, {"n": 9}),
        ("H", {"n": 9, "c": ("s", {"id": 1, "v": C(6)})}, None),
        ("H", {"n": 9, "c": ("z", NULL)}, None),
        ("I", {"id": 1, "c": ("v", C(5))}, {"id": 1}),
        ("I", {"id": 2, "c": ("v", C(True))}, None),
        ("I", {"id": 1, "c": ("z", NULL)}, None),
    ):
        kind, mine = types[name], canonical(types[name], value)
        for rule in RULES:
            data = encode(kind, value, rule)
            back = decode(kind, data, rule)
            assert canonical(kind, back, carrier(rule)) == mine, (name, rule, value, back)
            if rule in CANONICAL:
                assert short is None or encode(kind, short, rule) == data, (name, rule, value)
                assert encode(kind, back, rule) == data, (name, rule, back)
                assert transcode(kind, encode(kind, value, "der"), "der", rule) == data
    read = {rule: decode(types["B"], encode(types["B"], {"id": 1}, rule), rule) for rule in RULES}
    assert {back["v.resolved"] for back in read.values()} == {5}
    assert {rule: back["v"].hex() for rule, back in read.items()} == {
        **dict.fromkeys(("der", *TEXT), "020105"),
        **dict.fromkeys(("coer", "boer", "uper", "aper", "buper", "baper"), "0105"),
    }


def test_a_canonical_rule_refuses_a_component_at_its_default_whenever_its_type_is_told():
    """The DEFAULT is there in the encoding, before the component that tells its type or after it: no canonical encoder
    writes that (X.690 11.5, X.691 19.5, X.696 31.9, X.697), and the basic rules read it."""
    types = _types(_DEFAULTS)
    by_hand = {
        ("der", "B"): "3008800101a103020105", ("der", "A"): "300da008800101a103020105810109",
        ("der", "D"): "3005a003020105", ("coer", "B"): "80" "0101" "020105", ("coer", "D"): "80" "020105",
        ("coer", "E"): "80" "0101" "0102" "020105" "020106", ("uper", "B"): "8080810082" "80", ("uper", "D"): "8080" "4140",
        ("aper", "B"): "80" "0101" "020105", ("aper", "D"): "80" "020105",
        ("cjer", "B"): b'{"id":1,"v":5}'.hex(), ("cjer", "D"): b'{"v":5}'.hex(),
        ("cjer", "A"): b'{"d":{"id":1,"v":5},"n":9}'.hex(),
    }  # fmt: skip
    value = {"A": {"n": 9}, "B": {"id": 1}, "D": {}, "E": {"id": 1}}
    for (rule, name), data in by_hand.items():
        kind, data = types[name], bytes.fromhex(data)
        words = _refusal(decode, kind, data, rule)
        assert "DEFAULT" in words or "CANONICAL-JER writes" in words, (rule, name, words)
        back = decode(kind, data, BASIC[rule])
        assert canonical(kind, back, carrier(BASIC[rule])) == canonical(kind, value[name]), (rule, name, back)  # fmt: skip


#: Where the component is that tells the type of a DEFAULT, or of a part of one: a body, with the DEFAULT between `<<` and
#: `>>`; a value at it, the same with it left out, and one that has another.
_FURTHER = {
    "one out": (
        "SEQUENCE { h SEQUENCE { v KLT.&Type ({S}{@id}) <<DEFAULT INTEGER : 5>> }, id KLT.&id ({S}) }",
        {"id": 1, "h": {"v": C(5)}}, {"id": 1, "h": {}}, {"id": 1, "h": {"v": C(6)}},
    ),
    "two out": (
        "SEQUENCE { id KLT.&id ({S}), x SEQUENCE { h SEQUENCE { v KLT.&Type ({S}{@id}) } <<DEFAULT {v INTEGER : 5}>> } }",
        {"id": 1, "x": {"h": {"v": C(5)}}}, {"id": 1, "x": {}}, {"id": 1, "x": {"h": {"v": C(6)}}},
    ),
    "out of a list": (
        "SEQUENCE { l SEQUENCE OF SET { v KLT.&Type ({S}{@id}) <<DEFAULT INTEGER : 5>> }, id KLT.&id ({S}) }",
        {"id": 1, "l": [{"v": C(7)}, {"v": C(5)}]}, {"id": 1, "l": [{"v": C(7)}, {}]}, {"id": 1, "l": [{"v": C(5555)}]},
    ),
    "a list in it": (
        "SEQUENCE { h SEQUENCE { v SEQUENCE OF KLT.&Type ({S}{@id}) <<DEFAULT {INTEGER : 5, INTEGER : 6}>> }, id KLT.&id ({S}) }",
        {"id": 1, "h": {"v": [C(5), C(6)]}}, {"id": 1, "h": {}}, {"id": 1, "h": {"v": [C(6), C(5)]}},
    ),
    "one and two out": (
        "SEQUENCE { x SEQUENCE { h SEQUENCE { v KLT.&Type ({S}{@id}), w KLT.&Type ({S}{@x.k}) } "
        "<<DEFAULT {v INTEGER : 5, w BOOLEAN : TRUE}>>, k KLT.&id ({S}) }, id KLT.&id ({S}) }",
        {"id": 1, "x": {"k": 2, "h": {"v": C(5), "w": C(True)}}}, {"id": 1, "x": {"k": 2}},
        {"id": 1, "x": {"k": 2, "h": {"v": C(5), "w": C(False)}}},
    ),
    "an addition": (
        "SEQUENCE { h SEQUENCE { ..., v KLT.&Type ({S}{@id}) <<DEFAULT INTEGER : 5>> }, id KLT.&id ({S}) }",
        {"id": 1, "h": {"v": C(5)}}, {"id": 1, "h": {}}, {"id": 1, "h": {"v": C(6)}},
    ),
    "out of a string": (
        "SEQUENCE { o OCTET STRING (CONTAINING SEQUENCE { v KLT.&Type ({S}{@..id}) <<DEFAULT INTEGER : 5>> }), id KLT.&id ({S}) }",
        {"id": 1, "o": C({"v": C(5)})}, {"id": 1, "o": C({})}, {"id": 1, "o": C({"v": C(6)})},
    ),
}  # fmt: skip


def test_a_default_that_a_component_further_out_tells_has_one_encoding():
    """It is compared once the component is read that tells its type (10.10), however far out: CXER writes it out where it
    is left out (X.693 9.5), and the other canonical rules leave it out. In a string that makes the octets no encoding by
    the string's rules (11.4), which is for the checker to say."""
    for where, (body, value, short, other) in _FURTHER.items():
        kind = _types("T ::= " + body.replace("<<", "").replace(">>", ""))["T"]
        sender = _types("T ::= " + re.sub("<<.*>>", "OPTIONAL", body))["T"]
        for given in (value, short, other):
            _holds(kind, given, rules=CANONICAL, whole=given is not short)
            assert violations(kind, given) == [], (where, given)
        for rule in CANONICAL:
            assert encode(kind, value, rule) == encode(kind, short, rule), (where, rule)
            assert encode(kind, other, rule) == encode(sender, other, rule), (where, rule)
            data = encode(sender, value, rule)
            if rule == "cxer":
                assert data == encode(kind, value, rule), where
            elif where == "out of a string" and rule != "cjer":  # which has the value itself
                back = decode(kind, data, rule)
                assert "o.resolved" not in back, (rule, back)
                (words,) = violations(kind, back, carrier(rule))
                assert words.startswith(".o: ") and "equal to its DEFAULT" in words, words
            else:
                words = _refusal(decode, kind, data, rule)
                assert "equal to its DEFAULT" in words or "CANONICAL-JER writes" in words, (
                    where,
                    words,
                )
            back = decode(kind, data, BASIC[rule])
            assert canonical(kind, back, carrier(BASIC[rule])) == canonical(kind, value), (
                where,
                rule,
            )
            assert violations(kind, back, carrier(BASIC[rule])) == [], (where, rule, back)


def test_the_octets_of_a_string_at_its_default_are_the_schemas_by_every_rule():
    """What a module gives a string are its octets (X.680 22.9 aside), `0105` here: the 5 of OER and PER, and no INTEGER of
    DER's. A value that is written so by a rule is at the DEFAULT there, and no part of the message."""
    kind = _types(_DEFAULTS)["J"]
    for rule in ("der", "coer", "uper", "aper"):
        short = encode(kind, {}, rule)
        assert decode(kind, short, rule)["o"] == b"\x01\x05", rule
        for value in ({"o": C(5)}, {"l": [C(5)]}, {"o": C(5), "l": [C(5)]}):
            data = encode(kind, value, rule)
            assert (data == short) == (rule != "der"), (rule, value, data)
            back = decode(kind, data, rule)
            assert {name: back[name + ".resolved"] for name in value} == {
                name: [5] if name == "l" else 5 for name in value
            }, (rule, back)


#: Types with a DEFAULT whose open type nothing tells the type of, beside the same with OPTIONAL, as a peer has it who
#: knows more; what a value has besides; the DEFAULT's component, with DER's octets; and the octets of `sent`, which has it.
_UNTOLD = (
    ("SEQUENCE {{ v KLT.&Type {}, n INTEGER }}", "DEFAULT INTEGER : 5", {"n": 1}, FIVE, "80" "03" "020105" "0101"),
    ("SEQUENCE {{ id KLT.&id ({{X}}), v KLT.&Type ({{X}}{{@id}}) {} }}", "DEFAULT INTEGER : 5", {"id": 9}, FIVE, "80" "0109" "03" "020105"),
    (
        "SEQUENCE {{ v SEQUENCE {{ a KLT.&Type, b INTEGER }} {}, n NULL }}",
        "DEFAULT {a INTEGER : 5, b 1}", {"n": NULL}, {"a": FIVE, "b": 1}, "80" "03" "020105" "0101",
    ),
    (
        "SEQUENCE {{ v SEQUENCE OF CHOICE {{ a KLT.&Type, b INTEGER }} {}, n NULL }}",
        "DEFAULT {b : 1, a : INTEGER : 5}", {"n": NULL}, [("b", 1), ("a", FIVE)], "80" "0102" "81" "0101" "80" "03" "020105",
    ),
    ("SET {{ id KLT.&id ({{X}}), ..., v KLT.&Type ({{X}}{{@id}}) {} }}", "DEFAULT INTEGER : 5", {"id": 9}, FIVE, "80" "0109" "020780" "04" "03020105"),
)  # fmt: skip


def test_a_component_at_a_default_that_nothing_tells_the_type_of_stays_left_out():
    """What such an open type has by OER or PER, or in a text, no one here knows, and its octets in the schema are DER's:
    `020105`, which is 261 to a peer that does know the type. So a component that was left out is not there in the value
    that is read (X.680 25.12 has that mean the DEFAULT), and it is left out by the next rule too. Octets that a peer did
    send are what it sent, even those."""
    for body, default, others, five, sent in _UNTOLD:
        ours, theirs = (
            _types(f"T ::= {body.format(how)}\nX KLT ::= {{a, ...}}")["T"]
            for how in (default, "OPTIONAL")
        )
        for rule in RULES:
            if rule == "cxer":  # which writes it out (X.693 9.5), and has no type to write it by
                assert "10.19" in _refusal(encode, ours, others, rule), body
                data = encode(theirs, others, rule)
                if "..., v" in body:  # an addition, which an earlier version has not to write
                    assert decode(ours, data, rule) == others, body
                else:
                    words = _refusal(decode, ours, data, rule)
                    assert "CXER writes this value with" in words and "10.19" in words, words
                continue
            data = encode(theirs, others, rule)
            back = decode(ours, data, rule)
            assert back == ({**others, "v": five} if rule == "der" else others), (rule, back)
            assert encode(ours, back, rule) == data, (rule, back)
            assert canonical(ours, back, carrier(rule)) == canonical(ours, others), (rule, back)
            for other in RULES:
                if other != "cxer":
                    made = transcode(ours, data, rule, other)
                    assert made == encode(theirs, others, other), (rule, other, body)
        value = {**others, "v": five}
        assert encode(theirs, value, "coer").hex() == sent, body
        for rule in ("coer", "boer", "uper", "aper", "buper", "baper"):
            data = encode(theirs, value, rule)
            back = decode(ours, data, rule)
            assert back == value and encode(ours, back, rule) == data, (rule, back)
            assert canonical(ours, back, carrier(rule)) != canonical(ours, others), (rule, body)
            assert encode(ours, as_contained(ours, back, carrier(rule)), rule) == data, rule
            for other in ("coer", "uper", "baper"):
                assert transcode(ours, data, rule, other) == encode(theirs, value, other), rule
        # DER's octets say by themselves what they are, and so do BASIC-XER's digits for them
        assert encode(ours, value, "der") == encode(theirs, others, "der"), body
        words = _refusal(decode, ours, encode(theirs, value, "der"), "der")
        assert "equal to its DEFAULT" in words, words
        data = encode(theirs, value, "xer")
        assert transcode(ours, data, "xer", "coer") == encode(theirs, others, "coer"), body


def test_octets_that_no_table_tells_the_type_of_are_not_at_a_default():
    """A sender may know more objects of an extensible set (X.681 12.9), and of a type here unknown what it sends can be
    the very octets that the DEFAULT, of another type or value, has in DER: 261, by the length that OER and PER give it."""
    body = (
        "T ::= SEQUENCE { id KLT.&id ({X}), v KLT.&Type ({X}{@id}) DEFAULT INTEGER : 5, n NULL }\n"
    )
    ours = _types(body + "X KLT ::= {a, ...}")["T"]
    theirs = _types(body + "X KLT ::= {a | {&id 9, &Type INTEGER}, ...}")["T"]
    five = bytes.fromhex("020105")
    for rule, worked in (("coer", "80010903020105"), ("aper", "80010903020105"), ("uper", "80848181008280")):  # fmt: skip
        data = encode(theirs, {"id": 9, "v": C(261), "n": NULL}, rule)
        assert data.hex() == worked, rule
        back = decode(ours, data, rule)
        assert back == {"id": 9, "v": five, "n": NULL}, rule
        assert encode(ours, back, rule) == data, rule
    # DER's octets say by themselves what they are.
    short = encode(ours, {"id": 9, "n": NULL}, "der")
    assert encode(ours, {"id": 9, "v": five, "n": NULL}, "der") == short


#: Types with a DEFAULT in whose octets the type itself is, each with such a component by the name to be put there: in what a
#: string contains, and in an open type that the module says is of another type than the table or the constraint on it does.
_ENDLESS = (
    ("T ::= SEQUENCE {{ n INTEGER{} }}", ", {} OCTET STRING (CONTAINING T) DEFAULT '3003800101'H"),
    (
        "T ::= SEQUENCE {{ n KLT.&id ({{E}}){} }}\nU ::= SEQUENCE {{ n INTEGER }}\n"
        "E KLT ::= {{{{&id 1, &Type T}} | {{&id 2, &Type BOOLEAN}}}}",
        ", {} KLT.&Type ({{E}}{{@n}}) DEFAULT U : {{n 1}}",
    ),
    (
        "T ::= SEQUENCE {{ n INTEGER{} }}\nU ::= SEQUENCE {{ n INTEGER }}",
        ", {} KLT.&Type (T) DEFAULT U : {{n 1}}",
    ),
)


def test_a_default_whose_octets_hold_its_own_type_stays_left_out():
    """What a decoder would read of such a DEFAULT has the component left out in turn, and has no end; with two of them it
    would take 2^n steps to go n levels down. So a component that is left out stays so, which says the same under every rule
    (X.680 25.12), and one that is there is read. CXER writes every DEFAULT out (X.693 9.5) and has no encoding for this."""
    for body, component in _ENDLESS:
        for names in (("v",), ("v", "w")):
            kind = _types(body.format("".join(component.format(name) for name in names)))["T"]
            for rule in RULES:
                if rule == "cxer":
                    assert "recurses deeper than 64" in _refusal(encode, kind, {"n": 1}, rule)
                    continue
                data = encode(kind, {"n": 1}, rule)
                assert decode(kind, data, rule) == {"n": 1}, (rule, names)
            assert decode(kind, encode(kind, {"n": 1}, "der"), "ber") == {"n": 1}, names
            rules = [rule for rule in RULES if rule != "cxer"]
            _holds(kind, {"n": 1, "v": C({"n": 7})}, {"v.resolved": {"n": 7}}, rules)
    # that has the type itself in it, and not in octets, has an end, and is read, though what can be there beside it is octets
    kind = _types(
        "T ::= SEQUENCE { n KLT.&id ({S}), c CHOICE { t T, v KLT.&Type ({S}{@n}), z NULL } DEFAULT z : NULL }"
    )["T"]
    for rule in RULES:
        assert decode(kind, encode(kind, {"n": 1}, rule), rule) == {"n": 1, "c": ("z", NULL)}, rule
    kind = _types(
        """T ::= SEQUENCE { n KLT.&id ({S}), v KLT.&Type ({S}{@n}) OPTIONAL, kids SEQUENCE OF T DEFAULT {} }"""
    )["T"]
    for value in ({"n": 1}, {"n": 1, "kids": [{"n": 2}]}):
        for rule in RULES:
            wanted = {"n": 1, "kids": [{**kid, "kids": []} for kid in value.get("kids", ())]}
            assert decode(kind, encode(kind, value, rule), rule) == wanted, rule


def test_an_earlier_versions_message_lacks_additions_and_not_their_mandatory_ones():
    """X.680 25.12 has an addition that is left out be at its DEFAULT, and 25.13 and 25.15 have one be there only with the
    mandatory ones: one that a decoder fills in is not there, whatever octets its rule has for the DEFAULT, and with a
    row selected whose type the DEFAULT is not of."""
    ob = "d SEQUENCE { id KLT.&id ({S}), v KLT.&Type ({S}{@.id}) } DEFAULT {id 1, v INTEGER : 5}"
    v = "v KLT.&Type ({S}{@id}) DEFAULT INTEGER : 5"
    for body, value in (
        (f"SEQUENCE {{ id KLT.&id ({{S}}), ...<<, m INTEGER, {v}>> }}", {}),
        (f"SEQUENCE {{ id KLT.&id ({{S}}), ...<<, [[ m INTEGER, {v} ]]>> }}", {}),
        (f"SEQUENCE {{ id KLT.&id ({{S}}), ...<<, [[ {v}, m INTEGER ]], [[ {ob}, n INTEGER ]]>> }}", {}),
        (f"SET {{ id KLT.&id ({{S}}), ...<<, [[ m INTEGER, {ob} ]]>> }}", {}),
        (f"SEQUENCE {{ id KLT.&id ({{S}}), ...<<, m INTEGER, {ob}>>, ..., z NULL }}", {"z": NULL}),
        (f"SEQUENCE {{ h SEQUENCE {{ z NULL, ...<<, m INTEGER, {v}>> }}, id KLT.&id ({{S}}) }}", {"h": {"z": NULL}}),
    ):  # fmt: skip
        later = _types("T ::= " + body.replace("<<", "").replace(">>", ""))["T"]
        earlier = _types("T ::= " + re.sub("<<.*>>", "", body))["T"]
        for key in (1, 2):
            sent = {"id": key, **value}
            for rule in RULES:
                data = encode(earlier, sent, rule)
                back = decode(later, data, rule)
                assert canonical(later, back, carrier(rule)) == canonical(later, sent), (body, rule)
                holds = violations(later, back, carrier(rule)) == []
                assert holds == (violations(later, sent) == []) == (key == 1 or v not in body), (
                    body,
                    rule,
                    key,
                )
                if key == 1 and rule in CANONICAL and rule != "cxer":  # it writes DEFAULTs out
                    assert encode(later, back, rule) == data, (body, rule)


def test_an_alternative_that_a_text_rule_does_not_know_is_handed_on_among_open_types():
    """X.693 8.6.3, X.697 31.3: it is what came, also where the CHOICE has an open type or a structure with one too."""
    choice = "c CHOICE {{ v KLT.&Type ({{S}}{{@id}}), s SEQUENCE {{ v KLT.&Type ({{S}}{{@id}}) }}, ..., n NULL{} }}"
    ours, theirs = (
        _types(f"A ::= SEQUENCE {{ id KLT.&id ({{S}}), {choice.format(more)} }}")["A"]
        for more in ("", ", q SEQUENCE { w INTEGER }")
    )
    for its, text in (("xer", b"<q><w>5</w></q>"), ("jer", b'{"w":5}')):
        sent = encode(theirs, {"id": 1, "c": ("q", {"w": 5})}, its)
        back = decode(ours, sent, its)
        assert back == {"id": 1, "c": (Later(f"BASIC-{its.upper()}", "q"), text)}
        assert as_contained(ours, back, carrier(its)) == back == as_octets(ours, back, carrier(its))
        for rule in RULES:
            if rule == its:
                assert encode(ours, back, rule) == sent, rule
                continue
            words = _refusal(encode, ours, back, rule)
            assert "is sent on in the transfer syntax it came in, not in" in words, (rule, words)


def test_a_value_within_itself_is_followed_to_the_depth_that_a_decoder_reads():
    kind = _types("L ::= SEQUENCE { l L OPTIONAL, o OCTET STRING (CONTAINING INTEGER) }")["L"]
    value = {"o": b"\x02\x01\x05"}
    for _ in range(MAX_RECURSION):
        value = {"l": value, "o": b"\x02\x01\x05"}
    given = as_contained(kind, value, carrier("der"))
    assert encode(kind, given, "der") == encode(kind, value, "der")
    words = _refusal(as_contained, kind, {"l": value, "o": b""}, carrier("der"))
    assert f"L recurses deeper than {MAX_RECURSION} levels" in words, words


def _places(value, at=()):
    """Every place in `value`: the whole, and each part of a part."""
    yield at
    if isinstance(value, dict):
        parts = value.items()
    elif isinstance(value, list):
        parts = enumerate(value)
    elif isinstance(value, Contained):
        parts = ((C, value.value),)
    else:
        parts = ((tuple, value[1]),) if isinstance(value, tuple) else ()
    for name, inner in parts:
        yield from _places(inner, (*at, name))


def _with(value, at, other):
    """`value` with `other` in the place `at`."""
    if not at:
        return other
    name, *rest = at
    if name is C:
        return C(_with(value.value, rest, other))
    if name is tuple:
        return value[0], _with(value[1], rest, other)
    if isinstance(value, list):
        return [*value[:name], _with(value[name], rest, other), *value[name + 1 :]]
    return {**value, name: _with(value[name], rest, other)}


def test_a_value_that_is_none_of_its_type_is_refused_in_the_encoders_own_words():
    """In each place of a value, something else: an encoder writes it, where it is a value of that type too, or refuses it by
    name. No list or mapping is taken for the characters of a string, and what hands a value on leaves it as it is."""
    types = _types("""A ::= SEQUENCE { c CHOICE { id KLT.&id ({S}), n INTEGER }, v KLT.&Type ({S}{@c.id}) }
B ::= SET { id KLT.&id ({S}), l SEQUENCE OF KLT.&Type ({S}{@id}), c CHOICE { x KLT.&Type ({S}{@id}), s SEQUENCE { v KLT.&Type ({S}{@id}) } } }
D ::= SEQUENCE { o OCTET STRING (CONTAINING INTEGER), b BIT STRING (CONTAINING SET { a INTEGER }), l SET OF IA5String }""")
    others = (
        None, 5, "ab", b"\x05", [], {}, [1], (), ("id",), ("zz", 1), {"zz": 1, "y": 2}, C(None), C("x"), 1.5, object(),
        BitString(b"\x05", 3), {"id": 1}, True,
    )  # fmt: skip
    asked = 0
    for name, value in (
        ("A", {"c": ("id", 1), "v": C(5)}),
        ("B", {"id": 1, "l": [C(5)], "c": ("s", {"v": C(6)})}),
        ("D", {"o": C(5), "b": C({"a": 1}), "l": ["a"]}),
    ):
        kind = types[name]
        for at in _places(value):
            for other in others:
                made = _with(value, at, other)
                for act, *how in (
                    *((encode, rule) for rule in RULES),
                    (lambda of, given, _: encode_gser(of, given), "gser"),
                    *((act, carrier(rule)) for rule in ("der", "coer", "jer") for act in (as_octets, violations)),
                ):  # fmt: skip
                    try:
                        act(kind, made, *how)
                    except Asn1Error:
                        asked += 1
                assert as_contained(kind, made, carrier("coer")) is not None or made is None
                if at == ("l",) and other in ("ab", {"id": 1}) and not isinstance(other, bytes):
                    for rule in RULES:
                        assert "expected a list, got" in _refusal(encode, kind, made, rule), rule
    assert asked > 2000, asked


def test_a_copy_of_a_type_encodes_as_the_type_does():
    """What `opened` and `placed` work out for a type is kept on it, and holds for the components it was worked out of."""
    types = _types(
        _DEFAULTS + "F ::= " + _FURTHER["out of a string"][0].replace("<<", "").replace(">>", "")
    )
    for name, value in (
        ("B", {"id": 1, "v": C(7)}), ("B", {"id": 1}), ("E", {"id": 2, "l": [C(True)]}), ("G", {"n": 1, "m": 2}),
        ("F", {"id": 1, "o": C({"v": C(6)})}),
    ):  # fmt: skip
        kind = resolve(types[name])
        octets = {rule: encode(kind, value, rule) for rule in RULES}
        first, *rest = kind.components
        tagged = dataclasses.replace(first, tag=9)  # of which nothing is worked out yet
        for made in (copy.copy(kind), copy.deepcopy(kind), pickle.loads(pickle.dumps(kind))):
            for rule in RULES:
                assert encode(made, value, rule) == octets[rule], (name, rule)
                back = decode(made, octets[rule], rule)
                assert canonical(made, back, carrier(rule)) == canonical(kind, value), (name, rule)
            made.components = (tagged, *rest)
            assert encode(made, value, "coer") == octets["coer"], name
            assert encode(made, value, "der") != octets["der"], name
    kind, value = resolve(types["B"]), {"id": 1, "v": C(7)}
    ident, opened = kind.components
    made = copy.copy(kind)
    made.components = ident, dataclasses.replace(opened, name="w")
    for rule in ("der", "coer", "uper", "aper"):  # which write no names
        octets = encode(kind, value, rule)
        assert encode(made, {"id": 1, "w": C(7)}, rule) == octets, rule
        assert decode(made, octets, rule)["w.resolved"] == 7, rule
    kind, value = resolve(types["I"]), {"id": 1, "c": ("v", C(7))}
    ident, either = kind.components
    small = dataclasses.replace(either.type, alternatives=either.type.alternatives[1:])
    parts = ident, dataclasses.replace(either, type=small, default=("z", NULL))
    encode(Sequence(parts, "with an alternative less"), {"id": 1, "c": ("z", NULL)}, "der")
    small.alternatives = either.type.alternatives
    for rule in RULES:
        made = Sequence((ident, dataclasses.replace(either, type=small)), kind.name)
        assert encode(made, value, rule) == encode(kind, value, rule), rule


def test_no_codec_changes_the_schema_or_the_value_it_is_given():
    types = _types(_DEFAULTS)
    given = {"id": 1, "l": [C(5), C(6)]}
    before = copy.deepcopy(given)
    for name, short in (("A", {"n": 1}), ("B", {"id": 1}), ("D", {}), ("E", {"id": 1})):
        kind = resolve(types[name])
        schema = repr(kind)
        for rule in RULES:
            back = decode(kind, encode(kind, short, rule), rule)
            for comp in kind.components:
                if comp.has_default and isinstance(comp.default, (list, dict)):
                    assert back[comp.name] is not comp.default, (name, rule)
            encode(types["E"], given, rule)
        assert repr(kind) == schema and given == before, name


def test_ber_reads_what_der_refuses_with_the_open_types_resolved():
    """An indefinite length, a long one and a component at its DEFAULT, around and within an open type."""
    kind = _types(_DEFAULTS)["B"]
    data = bytes.fromhex("3080800101a1800281010500000000")
    tlv = decode_one(data)
    back = resolve(kind).decode(tlv, strictness=Strictness.BER)
    assert back["id"] == 1 and back["v.resolved"] == 5
    assert canonical(kind, back, carrier("ber")) == canonical(kind, {"id": 1})
