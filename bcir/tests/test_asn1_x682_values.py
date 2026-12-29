"""X.682 on values: which ones a table constraint or a contents constraint lets a component have, as the constraint checker
says (`bcir.asn1.admit`), and as the value generator chooses them (`bcir.asn1.generate`).

A simple table constraint gives a component the values or the types of any object of its set (X.682 10.6), a component
relation those of the objects that the components it names select (10.19, 10.20): one of those absent, the constraint is
not satisfied (10.18). An extensible set says less, for a sender may know more of its objects (X.681 12.9), but no other
with the value of a UNIQUE field that one of them has. The checker is asked by a table of values with what it must say,
worked out by hand; the generator is held to the checker, to every row being reached, and, over relations generated with
the structures around them (`RelationGen`), to what a second reading of the whole module says each value is related to.
"""

from __future__ import annotations

import itertools
import random
import re

from bcir.asn1 import admit
from bcir.asn1.admit import canonical, same_value, violations
from bcir.asn1.codec import NULL
from bcir.asn1.generate import random_value
from bcir.asn1.schema import Contained, as_contained, as_octets
from bcir.asn1.tags import Asn1Error
from bcir.asn1.tool import RULE_NAMES, carrier, decode, encode
from bcir.asn1.values import BitString
from bcir.frontends.asn1 import compile_module
from bcir.tests import asn1_lower_fixtures as lf
from bcir.tests.asn1_x680_rules import module
from bcir.tests.test_asn1_canonical_bytes import _calls

C = Contained
FIVE, TRUE, NUL = b"\x02\x01\x05", b"\x01\x01\xff", b"\x05\x00"  # in DER

#: KLT's &id is an identifier field; KLM has none. S and M are all of their objects; X and MX need not be.
_HEAD = """KLT ::= CLASS { &id INTEGER UNIQUE, &n INTEGER OPTIONAL, &Type OPTIONAL }
a KLT ::= {&id 1, &n 10, &Type INTEGER (0..99)}
b KLT ::= {&id 2, &n 20, &Type BOOLEAN}
d KLT ::= {&id 4, &n 40}
S KLT ::= {a | b | d}
X KLT ::= {a | b, ...}
KLM ::= CLASS { &id INTEGER, &Type }
M KLM ::= {{&id 1, &Type INTEGER} | {&id 1, &Type BOOLEAN} | {&id 2, &Type NULL}}
MX KLM ::= {M, ...}
KLO ::= CLASS { &link KLT, &Type }
O KLO ::= {{&link a, &Type INTEGER}, ...}
KLQ ::= CLASS { &k INTEGER UNIQUE, &link KLT }
Q KLQ ::= {{&k 1, &link a} | {&k 2, &link b}}
KLF ::= CLASS { &k INTEGER UNIQUE, &l SEQUENCE OF INTEGER, &s SEQUENCE { n INTEGER }, &c CHOICE { n INTEGER, z NULL },
  &o OCTET STRING (CONTAINING INTEGER) }
F KLF ::= {{&k 1, &l {1, 2}, &s {n 1}, &c n : 1, &o '020101'H} | {&k 2, &l {3}, &s {n 2}, &c z : NULL, &o '020102'H}}
"""


def _types(body: str) -> dict:
    return compile_module(module(_HEAD + body, "AUTOMATIC TAGS"), "values").module.types


#: A type, and values with what is wrong with each: where, and words of what is said, in order. Nothing is wrong with a
#: value alone in its row.
_CHECKED = (
    # 10.18 to 10.20: a component relation, and the simple table constraint of what it is related to
    (
        "SEQUENCE { id KLT.&id ({S}) OPTIONAL, v KLT.&Type ({S}{@id}) OPTIONAL }",
        [
            ({"id": 1, "v": C(5)},),
            ({"id": 1, "v": FIVE},),
            ({"id": 2, "v": C(True)},),
            ({},),
            ({"id": 4},),
            ({"v": C(5)}, ".v: ", "id, which its table constraint names, is absent (X.682 10.18)"),
            ({"v": FIVE}, ".v: ", "id, which its table constraint names, is absent (X.682 10.18)"),
            ({"id": 1, "v": C(100)}, ".v<open>: ", "outside the constraint (0..99)"),
            ({"id": 1, "v": C(True)}, ".v<open>: ", "is an int, not bool"),
            ({"id": 1, "v": TRUE}, ".v: ", "are not a value of the type its row selects"),
            ({"id": 1, "v": FIVE[:2]}, ".v: ", "are not one complete encoding"),
            ({"id": 1, "v": 5}, ".v: ", "is its contained encoding, bytes, not int"),
            ({"id": 4, "v": C(5)}, ".v: ", "has no &Type, so that no value of it can be there"),
            ({"id": 3}, ".id: ", "3 is in no row of its table (X.682 10.6 b)"),
            (
                {"id": 3, "v": FIVE},
                ".id: ", "3 is in no row of its table (X.682 10.6 b)",
                ".v: ", "no row of its inextensible table has &id 3 (X.682 10.19)",
            ),
        ],
    ),
    # 10.6 b with 10.20: a value field's, related to another
    (
        "SEQUENCE { id KLT.&id ({S}), n KLT.&n ({S}{@id}) }",
        [
            ({"id": 1, "n": 10},),
            ({"id": 4, "n": 40},),
            ({"id": 1, "n": 20}, ".n: ", "20 is in no row of its table (X.682 10.6 b)"),
        ],
    ),
    # and each to the other: they are one object's, and the type is that object's
    (
        "SEQUENCE { id KLT.&id ({S}{@n}), n KLT.&n ({S}{@id}), v KLT.&Type ({S}{@id, @n}) OPTIONAL }",
        [
            ({"id": 2, "n": 20, "v": C(False)},),
            (
                {"id": 2, "n": 10},
                ".id: ", "2 is in no row of its table",
                ".n: ", "10 is in no row of its table",
            ),
            (
                {"id": 2, "n": 10, "v": TRUE},
                ".id: ", "2 is in no row of its table",
                ".n: ", "10 is in no row of its table",
                ".v: ", "no row of its inextensible table has &id 2, &n 10 (X.682 10.19)",
            ),
        ],
    ),
    # 10.10: names that lead down, and levels up; each of a list's elements is asked
    (
        "SEQUENCE { h SEQUENCE { id KLT.&id ({S}) }, l SEQUENCE OF SEQUENCE { v KLT.&Type ({S}{@h.id}) } }",
        [
            ({"h": {"id": 1}, "l": [{"v": C(5)}, {"v": FIVE}]},),
            ({"h": {"id": 1}, "l": [{"v": C(5)}, {"v": C(True)}]}, ".l[1].v<open>: ", "not bool"),
            ({"h": {"id": 2}, "l": [{"v": FIVE}]}, ".l[0].v: ", "the type its row selects"),
        ],
    ),
    (
        "SEQUENCE { p CHOICE { x SEQUENCE { id KLT.&id ({S}) }, y NULL }, v KLT.&Type ({S}{@p.x.id}) OPTIONAL }",
        [
            ({"p": ("x", {"id": 2}), "v": C(True)},),
            ({"p": ("y", NULL)},),
            ({"p": ("y", NULL), "v": TRUE}, ".v: ", "p.x.id, which its table constraint names, is absent"),
        ],
    ),
    # X.680 25.12: one that is left out at its DEFAULT is there
    (
        "SEQUENCE { id KLT.&id ({S}) DEFAULT 2, v KLT.&Type ({S}{@id}) }",
        [
            ({"v": C(True)},),
            ({"v": C(5)}, ".v<open>: ", "not int"),
            ({"id": 1, "v": C(5)},),
        ],
    ),
    # and so is one that the relation is on, which not every row lets have its DEFAULT
    (
        "SEQUENCE { id KLT.&id ({S}), v KLT.&Type ({S}{@id}) DEFAULT INTEGER : 5, n KLT.&n ({S}{@id}) DEFAULT 10 }",
        [
            ({"id": 1},),
            ({"id": 2, "v": C(True), "n": 20},),
            ({"id": 2, "n": 20}, ".v: ", "are not a value of the type its row selects"),
            ({"id": 2, "n": 20, "v": FIVE}, ".v: ", "are not a value of the type its row selects"),
            ({"id": 2, "v": TRUE}, ".n: ", "10 is in no row of its table"),
            ({"id": 2, "v": TRUE, "n": 10}, ".n: ", "10 is in no row of its table"),
            ({"id": 4, "n": 40}, ".v: ", "has no &Type, so that no value of it can be there"),
        ],
    ),
    (
        "SEQUENCE { id KLT.&id ({S}) OPTIONAL, h SEQUENCE { n KLT.&n ({S}{@id}) DEFAULT 10, z NULL OPTIONAL } DEFAULT {} }",
        [
            ({"id": 1},),
            ({"id": 2, "h": {"n": 20}},),
            ({"id": 2}, ".h.n: ", "10 is in no row of its table"),
            ({"id": 2, "h": {}}, ".h.n: ", "10 is in no row of its table"),
            ({"id": 2, "h": {"n": 10}}, ".h.n: ", "10 is in no row of its table"),
            ({}, ".h.n: ", "id, which its table constraint names, is absent"),
        ],
    ),
    # by a column that the objects are linked to, for one of their own, and the other way round
    (
        "SEQUENCE { i KLQ.&link.&id ({Q}), k KLQ.&k ({Q}{@i}), n KLQ.&link.&n ({Q}{@k}) }",
        [
            ({"i": 1, "k": 1, "n": 10},),
            ({"i": 2, "k": 2, "n": 20},),
            ({"i": 2, "k": 1, "n": 10}, ".k: ", "1 is in no row of its table"),
            ({"i": 2, "k": 2, "n": 10}, ".n: ", "10 is in no row of its table"),
        ],
    ),
    # wherever in the component the relation is, and of whatever type the component is that has it
    (
        "SEQUENCE { id KLT.&id ({S}), l SEQUENCE OF KLT.&n ({S}{@id}) DEFAULT {10}, c CHOICE { n KLT.&n ({S}{@id}), z NULL } "
        "DEFAULT n : 10, o OCTET STRING (CONTAINING KLT.&Type ({S}{@id})) DEFAULT '020105'H }",
        [
            ({"id": 1},),
            ({"id": 2, "l": [], "c": ("z", NULL), "o": TRUE},),
            (
                {"id": 2},
                ".l[0]: ", "10 is in no row of its table",
                ".c:n: ", "10 is in no row of its table",
                ".o<contained>: ", "are not a value of the type its row selects",
            ),
        ],
    ),
    (
        "SEQUENCE { k KLF.&k ({F}), l KLF.&l ({F}{@k}) DEFAULT {1, 2}, s KLF.&s ({F}{@k}) DEFAULT {n 1}, "
        "c KLF.&c ({F}{@k}) DEFAULT n : 1, o KLF.&o ({F}{@k}) DEFAULT '020101'H }",
        [
            ({"k": 1},),
            ({"k": 2, "l": [3], "s": {"n": 2}, "c": ("z", NULL), "o": C(2)},),
            (
                {"k": 2},
                ".l: ", "[1, 2] is in no row of its table",
                ".s: ", "{'n': 1} is in no row of its table",
                ".c: ", "('n', 1) is in no row of its table",
                ".o: ", "is in no row of its table",
            ),
        ],
    ),
    # and no other constraint is asked of a DEFAULT that is left out: that one is outside of it is the module's own matter
    (
        "SEQUENCE { a INTEGER (0..5) DEFAULT 7 }",
        [({},), ({"a": 7}, ".a: ", "outside the constraint (0..5)")],
    ),
    # an addition at its DEFAULT is not there, so it wants no mandatory one before it (25.15), told from here or further out
    (
        "SEQUENCE { h SEQUENCE { ..., m NULL, v KLT.&Type ({S}{@id}) DEFAULT INTEGER : 5 }, id KLT.&id ({S}) }",
        [
            ({"id": 1, "h": {}},),
            ({"id": 1, "h": {"v": C(5)}},),
            ({"id": 1, "h": {"v": FIVE}},),
            ({"id": 1, "h": {"v": C(6)}}, ".h: ", "'v' is present without 'm', a mandatory one before it (X.680 25.15)"),
            ({"id": 2, "h": {"m": NULL}}, ".h.v: ", "are not a value of the type its row selects"),
        ],
    ),
    # X.681 12.9: the set may have more objects, none of them with the &id of one that is here
    (
        "SEQUENCE { id KLT.&id ({X}), n KLT.&n ({X}{@id}) OPTIONAL, v KLT.&Type ({X}{@id}) OPTIONAL }",
        [
            ({"id": 9, "n": 7, "v": NUL},),
            ({"id": 9, "v": C(5)}, ".v: ", "has its type from a row; none is here"),
            ({"id": 9, "v": NUL[:1]}, ".v: ", "are not one complete encoding"),
            ({"id": 1, "n": 20}, ".n: ", "20 is in no row of its table"),
            ({"id": 1, "v": TRUE}, ".v: ", "are not a value of the type its row selects"),
        ],
    ),
    # but with its &n, which is no identifier: so nothing is known of a type that this selects
    (
        "SEQUENCE { n KLT.&n ({X}), v KLT.&Type ({X}{@n}) }",
        [
            ({"n": 10, "v": TRUE},),
            ({"n": 10, "v": C(5)},),
            ({"n": 10, "v": C(True)}, ".v<open>: ", "not bool"),  # the type of the only one it knows
        ],
    ),
    ("SEQUENCE { n KLT.&n ({X}), id KLT.&id ({X}{@n}) }", [({"n": 10, "id": 1},), ({"n": 10, "id": 7},)]),
    # nor by an identifier of a class that its class has an object of
    ("SEQUENCE { k KLO.&link.&id ({O}), v KLO.&Type ({O}{@k}) }", [({"k": 1, "v": TRUE},), ({"k": 1, "v": C(5)},)]),
    # 10.21: at least one row where none is an identifier field; the types of several
    (
        "SEQUENCE { id KLM.&id ({M}), v KLM.&Type ({M}{@id}) }",
        [
            ({"id": 1, "v": FIVE},),
            ({"id": 1, "v": TRUE},),
            ({"id": 2, "v": C(NULL)},),
            ({"id": 2, "v": TRUE}, ".v: ", "are not a value of the type its row selects"),
            ({"id": 1, "v": NUL}, ".v: ", "a value of none of the types its rows select; the last: .v: "),
            ({"id": 1, "v": C(5)}, ".v: ", "a Contained value names no type: its rows have several"),
        ],
    ),
    (
        "SEQUENCE { id KLM.&id ({MX}), v KLM.&Type ({MX}{@id}) }",
        [({"id": 1, "v": NUL},), ({"id": 2, "v": TRUE},), ({"id": 7, "v": TRUE},), ({"id": 2, "v": C(NULL)},)],
    ),
    # 10.6 a: a simple table constraint of a type field gives it the type of any object
    (
        "KLT.&Type ({S})",
        [
            (FIVE,),
            (TRUE,),
            (NUL, "<root>: ", "a value of none of the types its rows select"),
            (C(5), "<root>: ", "a Contained value needs a table or a constraint to name its type"),
        ],
    ),
    ("KLT.&Type ({X})", [(NUL,), (NUL[:1], "<root>: ", "are not one complete encoding")]),
    ("KLT.&Type", [(NUL,), (C(5), "<root>: ", "needs a table or a constraint to name its type")]),
    # 11.1, 11.4: what a string contains
    (
        "OCTET STRING (CONTAINING INTEGER (0..99))",
        [
            (C(5),),
            (FIVE,),
            (C(100), "<contained>: ", "outside the constraint (0..99)"),
            (b"\x02\x01\x64", "<contained>: ", "outside the constraint (0..99)"),
            (TRUE, "<root>: ", "are not an encoding of the CONTAINING type"),
        ],
    ),
    (
        "BIT STRING (CONTAINING INTEGER)",
        [
            (C(5),),
            (BitString(FIVE, 0),),
            (BitString(b"\x02\x01\x00", 4), "<root>: ", "holds whole octets (X.682 11.4)"),
        ],
    ),
    # where a relation leads out of it
    (
        "SEQUENCE { id KLT.&id ({S}), o OCTET STRING (CONTAINING SEQUENCE { v KLT.&Type ({S}{@..id}) }) }",
        [
            ({"id": 2, "o": C({"v": C(True)})},),
            ({"id": 2, "o": b"\x30\x05\xa0\x03" + TRUE},),
            ({"id": 1, "o": b"\x30\x05\xa0\x03" + TRUE}, ".o<contained>.v: ", "the type its row selects"),
            ({"id": 1, "o": C({"v": C(True)})}, ".o<contained>.v<open>: ", "not bool"),
        ],
    ),
    (
        "SEQUENCE { id KLT.&id ({S}), o OCTET STRING (CONTAINING SEQUENCE { v KLT.&Type ({S}{@..id}) DEFAULT INTEGER : 5 }) }",
        [
            ({"id": 1, "o": C({})},),
            ({"id": 1, "o": b"\x30\x00"},),
            ({"id": 1, "o": b"\x30\x05\xa0\x03" + FIVE}, ".o: ", "is present and equal to its DEFAULT"),
            ({"id": 2, "o": C({})}, ".o<contained>.v: ", "the type its row selects"),
            ({"id": 2, "o": b"\x30\x00"}, ".o<contained>.v: ", "the type its row selects"),
        ],
    ),
    # 11.6: encoded by what ENCODED BY names, one that BCIR has not told by name
    (
        "OCTET STRING (CONTAINING INTEGER ENCODED BY {2 1 2 0})",
        [(C(5),), (FIVE, "<root>: ", "ENCODED BY {2 1 2 0} is no encoding rule of BCIR's")],
    ),
)  # fmt: skip


def test_a_value_is_held_to_the_rows_its_related_components_select():
    refused = 0
    for text, rows in _CHECKED:
        kind = _types(f"T ::= {text}")["T"]
        for value, *want in rows:
            said = violations(kind, value)
            assert len(said) == len(want) // 2, (text, value, said)
            for got, (place, words) in zip(said, zip(want[::2], want[1::2])):
                assert got.startswith(place) and words in got, (text, value, got, place, words)
            refused += bool(want)
    assert refused > 30, refused


def test_octets_are_judged_by_the_rule_they_are_written_by():
    """INTEGER (0..99) 5 is `02 01 05` under DER, `05` under COER and seven bits, `0a`, under PER. ENCODED BY keeps its
    own rule under each (X.682 11.6)."""
    types = _types("""T ::= SEQUENCE { id KLT.&id ({S}), v KLT.&Type ({S}{@id}), o OCTET STRING (CONTAINING INTEGER (0..99)),
  e OCTET STRING (CONTAINING INTEGER (0..99) ENCODED BY {2 1 2 1}) }""")
    octets = {"der": FIVE, "coer": b"\x05", "uper": b"\x0a"}
    for rule, own in octets.items():
        for other, theirs in octets.items():
            value = {"id": 1, "v": theirs, "o": theirs, "e": theirs}
            said = [line.split(":")[0] for line in violations(types["T"], value, carrier(rule))]
            want = ([] if rule == other else [".v", ".o"]) + ([] if other == "der" else [".e"])
            if (rule, other) == ("coer", "uper"):  # 0a is INTEGER 10 there
                want = [".e"]
            if (rule, other) == ("uper", "coer"):  # and 05 is 2, with a bit set after it
                want = [".v", ".o", ".e"]
            assert said == want, (rule, other, said, want)
        value = {"id": 1, "v": C(5), "o": C(5), "e": C(5)}
        assert not violations(types["T"], value, carrier(rule))
        given = {"id": 1, "v": own, "o": own, "e": FIVE}
        assert same_value(types["T"], value, given, carrier(rule))
        assert not same_value(types["T"], {**value, "o": C(6)}, given, carrier(rule))
        assert not same_value(types["T"], {**value, "e": C(6)}, given, carrier(rule))


def test_a_value_has_one_form_whoever_wrote_the_octets_in_it():
    """What an open type or a string holds is the same value as `Contained` and in the octets of each rule, whichever of
    the two is told from further out; octets that are no encoding of it are what they are."""
    types = _types("""T ::= SEQUENCE { id KLT.&id ({S}), o OCTET STRING (CONTAINING SEQUENCE {
    v KLT.&Type ({S}{@..id}), l SEQUENCE OF OCTET STRING (CONTAINING INTEGER) }) }
E ::= SEQUENCE { id KLT.&id ({S}), o BIT STRING (CONTAINING SEQUENCE { v KLT.&Type ({S}{@..id}) } ENCODED BY {2 1 1}) }
U ::= SEQUENCE { id KLT.&id ({X}), v KLT.&Type ({X}{@id}) }""")
    value = {"id": 1, "o": C({"v": C(5), "l": [C(1), C(300)]})}
    for name, given in (
        ("T", value),
        ("E", {"id": 1, "o": C({"v": C(5)})}),
        ("U", {"id": 1, "v": C(5)}),
    ):
        kind = types[name]
        mine = canonical(kind, given)
        for rule in ("der", "coer", "uper", "aper", "boer", "buper", "baper"):
            octets = as_octets(kind, given, carrier(rule))
            assert not isinstance(octets["o" if "o" in octets else "v"], Contained)
            assert canonical(kind, octets, carrier(rule)) == mine, (name, rule, octets)
            assert same_value(kind, given, octets, carrier(rule)), (name, rule)
    other = {"id": 1, "o": C({"v": C(5), "l": [C(1), C(301)]})}
    assert not same_value(types["T"], value, other)
    # ENCODED BY {2 1 1} is BER, which has more than one encoding of a value: the string has the octets it has (11.6)
    short, long = (
        BitString(b"\x30" + size + b"\xa0\x03" + FIVE, 0) for size in (b"\x05", b"\x81\x05")
    )
    assert not violations(types["E"], {"id": 1, "o": long})
    assert same_value(types["E"], {"id": 1, "o": C({"v": C(5)})}, {"id": 1, "o": short})
    assert not same_value(types["E"], {"id": 1, "o": short}, {"id": 1, "o": long})
    for one, two in ((NUL, b"\x05\x01\x00"), (FIVE, NUL)):  # octets of no known object
        assert same_value(types["U"], {"id": 9, "v": one}, {"id": 9, "v": one})
        assert not same_value(types["U"], {"id": 9, "v": one}, {"id": 9, "v": two})


def test_a_cell_with_an_open_type_in_it_is_the_value_under_every_rule():
    """The object's setting has the value in DER, and a value read by another rule has that rule's octets (X.681 14.6: the
    type of a variable-type value field is what its object has for it)."""
    types = _types("""KLV ::= CLASS { &k INTEGER UNIQUE, &Type, &val &Type }
Held ::= SEQUENCE { id KLT.&id ({S}), v KLT.&Type ({S}{@id}) }
V KLV ::= {{&k 1, &Type Held, &val {id 1, v INTEGER : 5}} | {&k 2, &Type INTEGER, &val 7}}
T ::= SEQUENCE { k KLV.&k ({V}), w KLV.&val ({V}{@k}) }""")
    for rule in ("der", "coer", "uper", "aper"):
        for inner, right in ((5, True), (6, False)):
            value = {"k": 1, "w": C({"id": 1, "v": C(inner)})}
            octets = as_octets(types["T"], value, carrier(rule))
            assert isinstance(octets["w"], bytes)
            for given in (value, octets):
                said = violations(types["T"], given, carrier(rule))
                assert (said == []) == right, (rule, given, said)
                assert right or len(said) == 1 and "is in no row of its table" in said[0], said
        assert violations(types["T"], {"k": 2, "w": C(7)}, carrier(rule)) == []
        assert violations(types["T"], {"k": 2, "w": C(8)}, carrier(rule))


# --- the values that a table selects by -----------------------------------------------------------------------------------------

#: A type, a value of it as a module writes it, once more in another form, and a second value; forms of the first and of
#: the second as a sender has them, and a value that is neither.
_KEYS = (
    (
        "GeneralizedTime",
        ('"2026122812Z"', '"20261228120000Z"', '"20261228130000Z"'),
        ("20261228120000Z", "2026122812Z", "2026122821+09"),
        ("2026122813Z",),
        "2026122814Z",
    ),
    (
        "UTCTime",
        ('"2612281200Z"', '"2612281300+0100"', '"2612281300Z"'),
        ("261228120000Z", "2612281300+0100"),
        ("261228130000Z",),
        "2612281400Z",
    ),
    (
        "DURATION",
        ('"P1Y0M3D"', '"P1Y3D"', '"P1Y4D"'),
        ("P1Y3D", "P1Y0M3D"),
        ("P1Y4D", "P1Y0M4D"),
        "P1Y3DT0H",
    ),
    (
        "BIT STRING {a(0), b(1)}",
        ("{b}", "'0100'B", "{a}"),
        (BitString(b"\x40", 6), BitString(b"\x40", 2)),
        (BitString(b"\x80", 7), BitString(b"\x80\x00", 0)),
        BitString(b"\xc0", 6),
    ),
    (
        "SEQUENCE {n INTEGER, d INTEGER DEFAULT 5}",
        ("{n 1}", "{n 1, d 5}", "{n 1, d 6}"),
        ({"n": 1}, {"n": 1, "d": 5}),
        ({"n": 1, "d": 6},),
        {"n": 2},
    ),
    ("SET OF INTEGER", ("{2, 1}", "{1, 2}", "{2}"), ([1, 2], [2, 1]), ([2],), [1, 1, 2]),
    (
        "CHOICE {t UTCTime, n INTEGER}",
        ('t : "2612281200Z"', 't : "261228120000Z"', "n : 1"),
        (("t", "261228120000Z"),),
        (("n", 1),),
        ("n", 2),
    ),
)
_RULES = tuple(rule for rule in RULE_NAMES if rule != "ber")  # which DER writes for


def _why(call, *args) -> str:
    try:
        got = call(*args)
    except Asn1Error as exc:
        return str(exc)
    raise AssertionError((args, got))


def test_a_table_selects_a_row_by_a_value_in_whichever_of_its_forms():
    """10.19 a) and b): by the value that a component has, however the sender wrote it or the module does. So each rule
    reads what it wrote, with the type that the row has, and the checker says what the rules do."""
    for of, (one, _again, two), first, second, neither in _KEYS:
        for field in ("&id", "&Ids"):
            rows = [key if field == "&id" else f"{{{key}}}" for key in (one, two)]
            kind = _types(f"""KLW ::= CLASS {{ {field} {of}, &T }}
W KLW ::= {{{{{field} {rows[0]}, &T INTEGER}} | {{{field} {rows[1]}, &T BOOLEAN}}}}
T ::= SEQUENCE {{ i KLW.{field} ({{W}}), t KLW.&T ({{W}}{{@i}}) }}""")["T"]
            for rule in _RULES:
                for forms, inside in ((first, 5), (second, True)):
                    for form in forms:
                        value = {"i": form, "t": C(inside)}
                        assert violations(kind, value) == [], value
                        back = decode(kind, encode(kind, value, rule), rule)
                        assert back["t.resolved"] == inside, (field, rule, form, back)
                        again = decode(kind, encode(kind, back, rule), rule)
                        assert again == back, (field, rule, form)
                value = {"i": neither, "t": FIVE}
                assert "no row of its inextensible table" in violations(kind, value)[1], value
                if rule in ("cxer", "jer", "cjer"):  # BASIC-XER writes the octets (X.681 14.6)
                    assert "10.19" in _why(encode, kind, value, rule), (rule, value)
                else:
                    back = decode(kind, encode(kind, value, rule), rule)
                    assert back["t"] == FIVE and "t.resolved" not in back, (rule, back)


def test_a_value_selects_by_what_it_is_wherever_it_stands():
    """A referenced component left out at its DEFAULT, one in a CHOICE, one further out, a recursive one; and a value set
    that may gain values has any, of a time as of an integer (X.681 12.9)."""
    table = """KLW ::= CLASS { &id GeneralizedTime UNIQUE, &T }
W KLW ::= {{&id "2026122812Z", &T INTEGER} | {&id "2026122813Z", &T BOOLEAN}}
"""
    relation = "KLW.&T ({W}{%s})"
    noon, one = "20261228120000Z", ("20261228130000Z", "2026122822+09")
    for body, values in (
        (
            f'SEQUENCE {{ i KLW.&id ({{W}}) DEFAULT "{one[1]}", t {relation % "@i"} }}',
            [
                ({"t": C(True)}, True),
                ({"i": noon, "t": C(5)}, 5),
                ({"i": one[0], "t": C(True)}, True),
            ],
        ),
        (
            f"SEQUENCE {{ c CHOICE {{ i KLW.&id ({{W}}) }}, t {relation % '@c.i'} }}",
            [({"c": ("i", noon), "t": C(5)}, 5), ({"c": ("i", one[0]), "t": C(True)}, True)],
        ),
        (
            f"SEQUENCE {{ i KLW.&id ({{W}}), l SEQUENCE OF SEQUENCE {{ t {relation % '@i'} }} }}",
            [({"i": noon, "l": [{"t": C(5)}, {"t": C(6)}]}, 6)],
        ),
    ):
        kind = _types(f"{table}T ::= {body}")["T"]
        for value, inside in values:
            assert violations(kind, value) == [], (body, value)
            for rule in _RULES:
                back = decode(kind, encode(kind, value, rule), rule)
                told = back["l"][-1] if "l" in back else back
                assert told["t.resolved"] == inside, (body, rule, back)
    kind = _types("""KLW ::= CLASS { &id R UNIQUE, &T }
R ::= SEQUENCE { n INTEGER DEFAULT 3, r R OPTIONAL }
W KLW ::= {{&id {r {n 3, r {}}}, &T INTEGER} | {&id {r {r {r {}}}}, &T BOOLEAN}}
T ::= SEQUENCE { i KLW.&id ({W}), t KLW.&T ({W}{@i}) }""")["T"]
    for rule in _RULES:
        value = {"i": {"n": 3, "r": {"r": {"n": 3}}}, "t": C(5)}
        assert decode(kind, encode(kind, value, rule), rule)["t.resolved"] == 5, rule
    for of, one, other in (("INTEGER", "1", 2), ("UTCTime", '"2612281200Z"', "261228130000Z")):
        for more in ("", ", ..."):
            kind = _types(f"""KLW ::= CLASS {{ &Ids {of}, &T }}
W KLW ::= {{{{&Ids {{{one}{more}}}, &T INTEGER}}}}
T ::= SEQUENCE {{ i KLW.&Ids ({{W}}), t KLW.&T ({{W}}{{@i}}) }}""")["T"]
            back = decode(kind, encode(kind, {"i": other, "t": FIVE}, "der"), "der")
            assert ("t.resolved" in back) == bool(more), (of, more, back)


def test_a_key_with_a_string_in_it_selects_by_what_the_rule_in_use_reads_there():
    """The octets that a module gives for a string with contents are the string's under every rule (11.4), so what they hold
    is one value in DER, in XER and in JER, and another one in OER and PER. The time beside them has its forms."""
    for of, cell, key in (
        ("OCTET STRING (CONTAINING INTEGER)", "'020105'H", lambda s: s),
        (
            "SEQUENCE { s OCTET STRING (CONTAINING INTEGER), g GeneralizedTime }",
            """{s '020105'H, g "2026122812Z"}""",
            lambda s: {"s": s, "g": "20261228120000Z"},
        ),
    ):
        kind = _types(f"""KLW ::= CLASS {{ &id {of} UNIQUE, &T }}
W KLW ::= {{{{&id {cell}, &T INTEGER}}}}
T ::= SEQUENCE {{ i KLW.&id ({{W}}), t KLW.&T ({{W}}{{@i}}) }}""")["T"]
        for rule in _RULES:
            inside = 261 if rule.endswith(("per", "oer")) else 5
            for held in (C(inside), FIVE):
                back = decode(kind, encode(kind, {"i": key(held), "t": C(7)}, rule), rule)
                assert back["t.resolved"] == 7, (of, rule, held, back)
                assert violations(kind, back, carrier(rule)) == [], (of, rule, back)
            if not rule.endswith(
                ("xer", "jer")
            ):  # which write no value of a type that nothing tells
                other = {"i": key(C(266 - inside)), "t": FIVE}
                back = decode(kind, encode(kind, other, rule), rule)
                assert "t.resolved" not in back, (of, rule, back)
                assert violations(kind, back, carrier(rule)) != [], (of, rule, back)
                drawn = random_value(kind, 1, octets=carrier(rule))
                assert violations(kind, drawn, carrier(rule)) == [], (of, rule, drawn)
    # the octets around a string are read by the rule that they are in, and not by the one of the string (11.6)
    kind = _types("""KLW ::= CLASS { &id OCTET STRING (CONTAINING INTEGER) UNIQUE, &T }
W KLW ::= {{&id '0105'H, &T INTEGER}}
T ::= SEQUENCE { i KLW.&id ({W}), o OCTET STRING (CONTAINING SEQUENCE { t KLW.&T ({W}{@..i}) } ENCODED BY {2 1 1}) }""")[
        "T"
    ]
    for five in (b"\x01\x05", b"\x02\x00\x05"):
        given = {"i": five, "o": C({"t": C(7)})}
        back = decode(kind, encode(kind, given, "boer"), "boer")
        assert back["o.resolved"]["t.resolved"] == 7 and back["i"] == five, back
        assert violations(kind, back, carrier("boer")) == [], back


def test_a_key_is_put_into_its_one_form_once_however_many_values_it_is_held_against():
    """A message can have a time as long as it is itself, and a table as many values as its module: one is read for each of
    the other no more often than once."""
    texts = [f"2026{month:02}{day:02}12Z" for month in range(1, 13) for day in range(1, 29)]
    sets = ["{" + " | ".join(f'"{text}"' for text in texts[at::4]) + "}" for at in range(4)]
    kept, asked = admit.canonical_time, []

    def counted(universal, text):
        asked.append(text)
        return kept(universal, text)

    for field, keys in (("&id", [f'"{text}"' for text in texts]), ("&Ids", sets)):
        rows = " | ".join(f"{{{field} {key}, &T INTEGER}}" for key in keys)
        kind = _types(f"""KLW ::= CLASS {{ {field} GeneralizedTime, &T }}
W KLW ::= {{{rows}}}
T ::= SEQUENCE {{ i KLW.{field} ({{W}}), t KLW.&T ({{W}}{{@i}}) }}""")["T"]
        for text, there in (("20261228120000." + "0" * 90 + "Z", True), ("2026122812.5Z", False)):
            octets = encode(kind, {"i": text, "t": b"\x02\x01\x05"}, "boer")
            asked.clear()
            admit.canonical_time = counted
            try:
                back = decode(kind, octets, "boer")
            finally:
                admit.canonical_time = kept
            assert ("t.resolved" in back) == there, (field, text)
            assert asked.count(text) == 1 and len(asked) == len(texts) + 1, (field, len(asked))


def test_a_time_that_has_no_canonical_text_selects_by_the_text_it_has():
    """A local time says no instant (X.690 11.7.1): it is the one text, and the canonical rules have none for it."""
    kind = _types("""KLW ::= CLASS { &id GeneralizedTime UNIQUE, &T }
W KLW ::= {{&id "2026122812", &T INTEGER}, ...}
T ::= SEQUENCE { i KLW.&id ({W}), t KLW.&T ({W}{@i}) }""")["T"]
    for rule in ("boer", "xer", "jer"):
        back = decode(kind, encode(kind, {"i": "2026122812", "t": C(5)}, rule), rule)
        assert back["t.resolved"] == 5, (rule, back)
    back = decode(kind, encode(kind, {"i": "20261228120000", "t": FIVE}, "boer"), "boer")
    assert "t.resolved" not in back, back


def columns():
    """Modules with a field of two columns, in one of which a value is in another form than in the other, by itself or in
    a value set; and values of the field that are in both, and ones that are not."""
    for of, (one, again, two), first, second, neither in _KEYS:
        for name, theirs in (("&id", one), ("&Ids", f"{{{one}}}")):
            text = f"""KLW ::= CLASS {{ {name} {of} }}
W KLW ::= {{{{{name} {theirs}}}}}
KLX ::= CLASS {{ &x W.{name} }}
Y KLX ::= {{{{&x {again}}} | {{&x {two}}}}}
T ::= SEQUENCE {{ a KLX.&x ({{Y}}) }}"""
            yield module(text, "AUTOMATIC TAGS"), first, (*second, neither)


def test_a_field_of_two_columns_has_what_is_in_both_whatever_the_form():
    """A class's field may itself be of a column (X.681 15.7), and an object writes its value there in a form of its own:
    whether that is one of the column's, the checker tells with the type."""
    for text, there, missing in columns():
        kind = compile_module(text, "columns").module.types["T"]
        for form in there:
            assert violations(kind, {"a": form}) == [], (text, form)
        for form in missing:
            assert "in no row of its table" in violations(kind, {"a": form})[0], (text, form)


#: The type that a value of an open type has, another that a type constraint names, a value, and whether it is one of the
#: other too. One value of the model may be a value of either, and one string of octets an encoding by either under OER
#: and PER, whose octets say nothing of their type; its tags in DER tell which types it is of.
_OF_WHICH_TYPE = (
    ("SEQUENCE OF INTEGER", "SET OF INTEGER", [1, 2], False),
    ("SEQUENCE { x INTEGER }", "SET { x INTEGER }", {"x": 1}, False),
    ("SEQUENCE { x INTEGER }", "SEQUENCE { x [5] INTEGER }", {"x": 1}, False),
    ("SEQUENCE { x INTEGER }", "SEQUENCE { x INTEGER, y NULL OPTIONAL }", {"x": 1}, True),
    ("OCTET STRING", "KLT.&Type", b"\2\1\5", True),
    ("OCTET STRING", "KLT.&Type (INTEGER)", b"\2\1\5", False),
    ("KLT.&Type (INTEGER)", "OCTET STRING", C(5), False),
    ("IA5String", "UTF8String", "ab", False),
    ("DATE", "TIME-OF-DAY", "2026-12-28", False),
    ("INTEGER", "[5] INTEGER", 5, False),
    ("INTEGER", "ENUMERATED { a(5) }", 5, False),
    ("INTEGER", "INTEGER (0..7)", 5, True),
    ("INTEGER", "INTEGER (0..7)", 9, False),
    ("INTEGER (0..7)", "INTEGER", 5, True),
    ("INTEGER (0..7)", "INTEGER (0..99)", 5, True),
    ("SEQUENCE OF INTEGER (0..7)", "SEQUENCE OF INTEGER", [5, 0], True),
    ("OCTET STRING (CONTAINING INTEGER)", "OCTET STRING", C(5), True),
    (
        "SEQUENCE { v KLT.&Type (BOOLEAN) }",
        "SEQUENCE { v KLT.&Type (NULL) }",
        {"v": C(True)},
        False,
    ),
    (
        "SEQUENCE { v KLT.&Type (BOOLEAN) }",
        "SEQUENCE { v KLT.&Type (BOOLEAN | NULL) }",
        {"v": C(True)},
        True,
    ),
)


def test_a_value_of_an_open_type_is_of_a_type_by_its_tags():
    """X.680 51.6: a value of the type that a table or a constraint tells is one of another that a constraint names if it
    has an encoding as that, by whatever rule it came."""
    for told, other, value, one in _OF_WHICH_TYPE:
        types = _types(f"""T ::= SEQUENCE {{ v KLT.&Type ({told}) (ALL EXCEPT ({other})) }}
U ::= SEQUENCE {{ k KLR.&k ({{R}}), v KLR.&Type ({{R}}{{@k}}) ({other}) }}
W ::= SEQUENCE {{ k KLR.&k ({{R}}), v KLR.&Type ({{R}}{{@k}}) }} (WITH COMPONENTS {{..., v ({other})}})
KLR ::= CLASS {{ &k INTEGER UNIQUE, &Type }}
R KLR ::= {{{{&k 1, &Type {told}}}}}""")
        for name, given, right in (
            ("T", {"v": C(value)}, not one),
            ("U", {"k": 1, "v": C(value)}, one),
            ("W", {"k": 1, "v": C(value)}, one),
        ):
            kind = types[name]
            for rule in _RULES:
                back = decode(kind, encode(kind, given, rule), rule)
                for held, by in ((given, "der"), (back, rule)):
                    said = violations(kind, held, carrier(by))
                    assert (said == []) == right, (told, other, name, rule, held, said)
                    assert right or "outside the constraint" in said[0], (told, other, rule, said)


# --- the cost of several types ------------------------------------------------------------------------------------------------

_SAME = """T ::= SEQUENCE { v KLP.&Type ({P}) }
KLP ::= CLASS { &id INTEGER UNIQUE, &Type }
P KLP ::= {{&id 1, &Type T} | {&id 2, &Type U} | {&id 3, &Type INTEGER (0..5)}}
U ::= SEQUENCE { w KLP.&Type ({P}) }"""


def test_octets_that_may_be_of_several_types_are_tried_once_as_each():
    """T and U are two types with one encoding, so that octets nested n deep are of either at every level, 2^n ways in
    all. A value of none is told as one at the outermost level, with the last place it was found wrong at."""
    kind = _types(_SAME)["T"]
    for last, right in ((5, True), (9, False)):
        costs = {}
        for depth in (4, 5, 10):
            octets = bytes([2, 1, last])
            for _ in range(depth):
                octets = bytes([0x30, len(octets) + 2, 0xA0, len(octets)]) + octets
            said, costs[depth] = _calls(violations, kind, {"v": octets})
            assert (said == []) == right and len(said) <= 1, (last, depth, said)
        assert costs[10] < 4 * costs[5], costs
        assert right or said[0].startswith(".v: ") and "a value of none of the types" in said[0], (
            said
        )
    # The same octets are asked anew where another component has other rows for them.
    kind = _types("""T ::= SEQUENCE OF SEQUENCE { id KLM.&id ({N}), v KLM.&Type ({N}{@.id}) }
N KLM ::= {{&id 1, &Type INTEGER} | {&id 1, &Type BOOLEAN} | {&id 2, &Type BOOLEAN} | {&id 2, &Type NULL}}""")[
        "T"
    ]
    one, two = {"id": 1, "v": FIVE}, {"id": 2, "v": FIVE}
    for value, wrong in (([one, two, one], "[1].v: "), ([two, one], "[0].v: "), ([one, one], None)):
        said = violations(kind, value)
        assert [line.split(":")[0] + ": " for line in said] == [wrong] * (wrong is not None), said


def test_what_a_default_leaves_out_is_asked_at_each_place_and_told_of_each_value():
    """A component left out within another's DEFAULT, whose own DEFAULT may be no value of the type that its table has for it
    there. That is one question for each component at each place in the DEFAULT, however often a value has that."""
    table = (
        "E KLT ::= {{&id 1, &Type T} | {&id 2, &Type BOOLEAN}}\nT ::= SEQUENCE { n KLT.&id ({E}), "
    )
    one = table + "v KLT.&Type ({E}{@n}) DEFAULT BOOLEAN : TRUE }\n"  # of 2, and no value of 1's
    two = one.replace(" }\n", ", w KLT.&Type ({E}{@n}) DEFAULT INTEGER : 5 }\n")  # of neither
    for body, value, wanted in (
        (one + "R ::= SEQUENCE { t T DEFAULT {n 2} }", {}, []),
        (one + "R ::= SEQUENCE { t T DEFAULT {n 1} }", {}, [".t.v"]),
        (two + "R ::= SEQUENCE { t T DEFAULT {n 2} }", {}, [".t.w"]),
        (two + "R ::= SEQUENCE { t T DEFAULT {n 1} }", {}, [".t.v", ".t.w"]),
        (one + "R ::= SEQUENCE { l SEQUENCE OF T DEFAULT {{n 2}, {n 1}} }", {}, [".l[1].v"]),
        (one + "R ::= SEQUENCE { l SEQUENCE OF T DEFAULT {{n 1}, {n 2}} }", {}, [".l[0].v"]),
        (
            one + "R ::= SEQUENCE OF SEQUENCE { t T DEFAULT {n 1} }",
            [{}, {}, {"t": {"n": 2}}, {}],
            ["[0].t.v", "[1].t.v", "[3].t.v"],
        ),
    ):
        said = violations(_types(body)["R"], value)
        assert [line.split(": ")[0] for line in said] == wanted, (body, said)


def test_a_default_that_leaves_its_own_component_out_has_no_end():
    """An open type at a DEFAULT that the module gives another type than the table does: of the table's it is a value of T,
    with the component left out once more. The checker says that it has no end, and does not ask it on each of the n! ways
    from one of n such components to the next. A string's octets are what it has, whatever they say, and have an end."""
    table = "E KLT ::= {{&id 1, &Type T} | {&id 2, &Type BOOLEAN}}\nU ::= SEQUENCE { n INTEGER }\n"
    for names in ("v", "vw", "vwxyz"):
        open_, held = (
            _types(
                f"{table}T ::= SEQUENCE {{ n KLT.&id ({{E}}){''.join(each % name for name in names)} }}"
            )["T"]
            for each in (
                ", %s KLT.&Type ({E}{@n}) DEFAULT U : {n 1}",
                ", %s OCTET STRING (CONTAINING T) DEFAULT '3003800101'H",
            )
        )
        said = violations(open_, {"n": 1})
        assert said and all(
            "left out in turn, and so no end (X.680 3.8.61)" in line for line in said
        ), said
        assert len(said) <= len(names) ** 3, len(said)
        given = {name: C({"n": 2, **{other: C(True) for other in names}}) for name in names}
        assert violations(open_, {"n": 1, **given}) == [], names
        said = violations(open_, {"n": 2})
        assert [line.split(": ")[0] for line in said] == [f".{name}" for name in names], said
        assert violations(held, {"n": 1}) == [], names
        octets = bytes.fromhex("3003800101")
        for kind in (open_, held):
            assert same_value(kind, {"n": 1}, {"n": 1, "v": octets}), names
            assert not same_value(kind, {"n": 1}, {"n": 1, "v": octets[:4] + b"\x02"}), names
            for seed in range(4 if len(names) < 3 else 0):  # and a value of each of five takes long
                value = random_value(kind, seed)
                assert violations(kind, value) == [], (names, seed, value)


# --- the generator --------------------------------------------------------------------------------------------------------------

#: Types a value has to be found for by going from one component to another, and how many of S's rows a value of each may be of.
_GENERATED = (
    ("SEQUENCE { v KLT.&Type ({S}{@id}), id KLT.&id ({S}) }", 2),
    ("SET { v KLT.&Type ({S}{@id}) OPTIONAL, id KLT.&id ({S}) OPTIONAL }", 3),
    ("SEQUENCE { id KLT.&id ({S}{@n}), n KLT.&n ({S}{@id}), v KLT.&Type ({S}{@n, @id}) OPTIONAL }", 3),
    ("SEQUENCE { h SEQUENCE { id KLT.&id ({S}) } OPTIONAL, l SEQUENCE OF SEQUENCE { v KLT.&Type ({S}{@h.id}) } }", 3),
    ("SEQUENCE { p CHOICE { x SEQUENCE { id KLT.&id ({S}) }, y NULL }, v KLT.&Type ({S}{@p.x.id}) OPTIONAL }", 3),
    ("SEQUENCE { id KLT.&id ({S}) DEFAULT 2, v KLT.&Type ({S}{@id}) }", 2),
    ("SEQUENCE { id KLT.&id ({S}), o OCTET STRING (CONTAINING SEQUENCE { v KLT.&Type ({S}{@..id}) }) }", 2),
    ("SEQUENCE { v KLT.&Type ({S}{@id}), w KLT.&Type ({S}{@id}), id KLT.&id ({S}) }", 2),
    ("SEQUENCE { id KLT.&id ({X}), v KLT.&Type ({X}{@id}) }", 2),
    ("SEQUENCE { id KLT.&id ({Y}), n KLT.&n ({Y}{@id}), v KLT.&Type ({Y}{@n}) }  Y KLT ::= {...}", None),
    ("SEQUENCE { id KLT.&id ({S}), v KLT.&Type ({S}{@id}) DEFAULT INTEGER : 5 }", 2),
    ("SEQUENCE { n KLT.&n ({S}{@id}) DEFAULT 10, id KLT.&id ({S}) }", 3),
    ("SEQUENCE { h SEQUENCE { n KLT.&n ({S}{@id}) } DEFAULT {n 20}, id KLT.&id ({S}) DEFAULT 4 }", 3),
    ("SEQUENCE { id KLT.&id ({S}), h SEQUENCE { n KLT.&n ({S}{@id}) DEFAULT 10 }, ..., m NULL, n KLT.&n ({S}{@id}) DEFAULT 40 }", 3),
    ("SEQUENCE { id KLT.&id ({S}), o OCTET STRING (CONTAINING SEQUENCE { v KLT.&Type ({S}{@..id}) DEFAULT BOOLEAN : TRUE }) }", 2),
    ("SEQUENCE { id KLM.&id ({M}), v KLM.&Type ({M}{@id}) }", 2),
    ("SEQUENCE { id INTEGER, v KLT.&Type ({S}) }", None),
    ("SEQUENCE { v KLT.&Type } (WITH COMPONENTS {v (INTEGER)})", None),
    ("SEQUENCE { e H DEFAULT {id 2, v BOOLEAN : TRUE}, z NULL }  H ::= SEQUENCE { id KLT.&id ({S}), v KLT.&Type ({S}{@id}) }", 2),
    ("SEQUENCE { o OCTET STRING (CONTAINING INTEGER (0..99)), b BIT STRING (CONTAINING T) OPTIONAL }", None),
)  # fmt: skip


def _parts(value) -> list:
    """`value` and every value in it."""
    inside = {
        Contained: lambda: [value.value],
        dict: lambda: list(value.values()),
        list: lambda: value,
        tuple: lambda: [value[1]] if len(value) == 2 else [],
    }.get(type(value), list)()
    return [value, *(part for inner in inside for part in _parts(inner))]


def test_a_generated_value_is_one_the_checker_admits_by_every_rule():
    """Without octets, and with those of each rule, which are of the same value for one seed: this can be told but of an
    open type that no table gives one type, whose octets say nothing by themselves. Every row that a type can have a value
    of is reached."""
    for text, rows in _GENERATED:
        kind = _types(f"T ::= {text}")["T"]
        for seed in range(60):
            value = random_value(kind, seed, octets=None)
            assert violations(kind, value) == [], (text, value)
            for rule in ("der", "coer", "uper", "aper"):
                given = random_value(kind, seed, octets=carrier(rule))
                assert violations(kind, given, carrier(rule)) == [], (text, rule, given)
                untold = any(isinstance(part, bytes) for part in _parts(value))
                assert untold or same_value(kind, value, given, carrier(rule)), (text, rule, given)
                assert not any(isinstance(part, Contained) for part in _parts(given)), (text, given)
        inside = (
            part for seed in range(400) for part in _parts(random_value(kind, seed, octets=None))
        )
        reached = {part["id"] for part in inside if isinstance(part, dict) and "id" in part}
        assert rows is None or len(reached) == rows, (text, reached)


def test_a_relation_that_no_object_satisfies_has_no_value():
    """10.18 to 10.20, and 10.6: a component that has to be there, of an object without its type, or related to one that
    cannot be; no object with both of two values."""
    head = """KLN ::= CLASS { &id INTEGER UNIQUE, &n INTEGER, &Type OPTIONAL }
N KLN ::= {{&id 1, &n 10} | {&id 2, &n 20}}
"""
    for body, words in (
        (
            "KLN.&Type ({N})",
            "its table has no row here that sets &Type, so no value of it exists (X.682 10.6, 10.20)",
        ),
        (
            "SEQUENCE { id KLN.&id ({N}), v KLN.&Type ({N}{@id}) }",
            "no row of a table has values for id and a &Type (X.682 10.20)",
        ),
        (
            "SEQUENCE { id KLN.&id ({N}) (1), n KLN.&n ({N}) (20), v KLN.&n ({N}{@id, @n}) }",
            "no row of a table has values for id, n",
        ),
    ):
        kind = _types(head + f"T ::= {body}")["T"]
        for seed in range(5):
            try:
                value = random_value(kind, seed)
            except Asn1Error as refusal:
                assert words in str(refusal), (body, str(refusal))
            else:
                raise AssertionError((body, value))


def _flipped(gen: lf.RelationGen, value, place=()):
    """`value` with every component that others can be related to of the other object."""
    kind = gen.kinds[place]
    if kind in gen.KEYS:
        return {1: 2, 2: 1, 10: 20, 20: 10}[value]
    if place not in gen.parts:
        return value
    if kind == "CONTAINING":
        return Contained(_flipped(gen, value.value, (*place, "of")))
    if kind == "CHOICE":
        return value[0], _flipped(gen, value[1], (*place, value[0]))
    if kind in gen.RECORDS:
        return {name: _flipped(gen, inner, (*place, name)) for name, inner in value.items()}
    return [_flipped(gen, inner, (*place, "of")) for inner in value]


def _never_both(gen: lf.RelationGen) -> bool:
    """Whether two of the components that the related type is related to are of two alternatives of one CHOICE."""
    records = [
        gen.place[:k] for k in range(len(gen.place)) if gen.kinds[gen.place[:k]] in gen.RECORDS
    ]
    places = [(*records[-1 - up], *names) for names, up, _field in gen.relation]
    for one, two in itertools.combinations(places, 2):
        apart = next((k for k, (a, b) in enumerate(zip(one, two)) if a != b), None)
        if apart is not None and gen.kinds[one[:apart]] == "CHOICE":
            return True
    return False


def test_generated_relations_bind_the_components_that_they_name():
    """Where a value of the related type is, those it is related to are there, all of one object, whose type or value it
    has: by the places of both in the whole. Of the other object, the value is refused."""
    values = related = flipped = without = 0
    for gen in lf.relation_modules(700, seed=2027):
        if gen.relation is None:
            continue
        kind = compile_module(gen.text, "relations").module.types["A"]
        for seed in range(3):
            try:
                value = random_value(kind, seed, octets=None)
            except Asn1Error as refusal:  # one of two is absent always (10.18)
                assert _never_both(gen) and "10.20" in str(refusal), (str(refusal), gen.text)
                without += 1
                continue
            assert violations(kind, value) == [], (value, gen.text)
            values += 1
            found = gen.within(value)
            for there, beside in found:
                rows = {None if key is None else key if key < 10 else key // 10 for key in beside}
                assert len(rows) == 1 and rows <= {1, 2}, (value, gen.text)
                row = rows.pop()
                right = (
                    there == 10 * row
                    if gen.field == "&n"
                    else type(there.value) is (int, bool)[row - 1]
                )
                assert right, (value, gen.text)
                related += 1
            if found:
                said = violations(kind, _flipped(gen, value))
                assert said and all(
                    re.search("10.19|10.6|INTEGER|BOOLEAN", line) for line in said
                ), (
                    said,
                    value,
                    gen.text,
                )
                flipped += 1
    assert values > 600 and related > 300 and flipped > 250, (values, related, flipped)
    assert 0 < without < 10, without


def _defaulted(rng: random.Random) -> str:
    """A SEQUENCE with up to three components in each of which a value is related to its `id`, and has a DEFAULT as often
    as not, in one of the places that a relation may be on."""

    def related(at: str, name: str) -> str:
        field, values = rng.choice(
            [("&n", ("10", "20", "40")), ("&Type", ("INTEGER : 5", "BOOLEAN : TRUE"))]
        )
        after = rng.choice(["", " OPTIONAL", *(f" DEFAULT {value}" for value in values)])
        return f"{name} KLT.{field} ({{S}}{{{at}}}){after}"

    items = [
        "id KLT.&id ({S})" + rng.choice(["", " DEFAULT 1", " DEFAULT 2", " DEFAULT 4", " OPTIONAL"])
    ]
    for at in range(rng.randint(1, 3)):
        items.append(
            rng.choice(
                [
                    related("@id", f"a{at}"),
                    f"b{at} SEQUENCE {{ {related('@id', 'x')}, z NULL OPTIONAL }}"
                    + rng.choice(["", " OPTIONAL"]),
                    f"c{at} OCTET STRING (CONTAINING SEQUENCE {{ {related('@..id', 'x')} }})",
                    f"l{at} SEQUENCE OF SEQUENCE {{ {related('@id', 'x')} }}"
                    + rng.choice(["", " DEFAULT {}"]),
                    f"o{at} CHOICE {{ p SEQUENCE {{ {related('@id', 'x')} }}, q NULL }}",
                ]
            )
        )
    rng.shuffle(items)
    if rng.random() < 0.4:
        items.insert(rng.randint(1, len(items) - 1), "...")
    return "SEQUENCE { " + ", ".join(items) + " }"  # fmt: skip


def test_a_generated_value_has_its_defaults_where_its_rows_let_it():
    """X.680 25.12 with X.682 10.19: what the checker says of a value with a component left out is what it says of the one
    that a decoder gives, with the DEFAULT in its place; and the generator leaves none out where no row has the DEFAULT."""
    rng, left_out, given = random.Random(682), 0, 0
    for _ in range(120):
        text = _defaulted(rng)
        kind = _types(f"T ::= {text}")["T"]
        for seed in range(3):
            value = random_value(kind, seed, octets=None)
            assert violations(kind, value) == [], (text, value)
            for rule in ("der", "coer", "uper", "cxer"):
                back = decode(kind, encode(kind, value, rule), rule)
                assert violations(kind, back, carrier(rule)) == [], (text, rule, value, back)
                assert same_value(kind, value, back, carrier(rule)), (text, rule, value, back)
            left_out += sum(comp.has_default and comp.name not in value for comp in kind.components)
            given += sum(comp.has_default and comp.name in value for comp in kind.components)
    assert left_out > 40 and given > 60, (left_out, given)


def test_a_generated_value_leaves_out_a_default_that_nothing_tells_the_type_of():
    """Its octets are the module's, DER's, so that a value for every rule cannot have them; and what the value has otherwise
    at that place comes back by every rule that has octets there. A DEFAULT of which the type is told is still given."""
    told = 0
    for body, five in (
        ("SEQUENCE { v KLT.&Type DEFAULT INTEGER : 5, n INTEGER }", FIVE),
        ("SEQUENCE { v SEQUENCE { w KLT.&Type, n NULL } DEFAULT {w INTEGER : 5, n NULL}, n NULL }", {"w": FIVE, "n": NULL}),
        ("SEQUENCE { id KLT.&id ({S}), v KLT.&Type ({S}{@id}) DEFAULT INTEGER : 5 }", C(5)),
    ):  # fmt: skip
        kind = _types(f"T ::= {body}")["T"]
        for seed in range(60):
            value = random_value(kind, seed, octets=None)
            told += value.get("v") == five == C(5)
            assert value.get("v") != five or five == C(5), (body, seed, value)
            for rule in ("der", "coer", "uper", "aper", "xer"):
                back = decode(kind, encode(kind, value, rule), rule)
                assert same_value(kind, value, back, carrier(rule)), (body, rule, value, back)
    assert told > 3, told


def test_a_generated_values_octets_are_those_of_the_rule_asked_for():
    """Of an open type that no table tells the type of too, which has them from the start: DER's without `octets`, and in
    a string those of the rule that the string is encoded with (X.682 11.4, 11.6)."""
    types = _types("""T ::= SEQUENCE { id KLT.&id ({X}), v KLT.&Type ({X}{@id}), w KLT.&Type,
  o OCTET STRING (CONTAINING In), e OCTET STRING (CONTAINING In ENCODED BY {2 1 2 1}) }
In ::= SEQUENCE { w KLT.&Type }
Int ::= INTEGER""")
    kind, inner, number = types["T"], types["In"], types["Int"]
    of = {
        1: compile_module(module("I ::= INTEGER (0..99)", "AUTOMATIC TAGS"), "i").module.types["I"]
    }
    of[2] = compile_module(module("B ::= BOOLEAN", "AUTOMATIC TAGS"), "b").module.types["B"]
    for seed in range(40):
        value = random_value(kind, seed, octets=None)
        assert isinstance(value["v"], Contained) and isinstance(value["w"], bytes), value
        places = (value, value["o"].value, value["e"].value)
        numbers = [decode(number, there["w"], "der") for there in places]
        for rule in ("der", "coer", "uper", "aper"):
            given = random_value(kind, seed, octets=carrier(rule))
            assert given["v"] == encode(of[value["id"]], value["v"].value, rule), (rule, given)
            assert decode(number, given["w"], rule) == numbers[0], (rule, value, given)
            inside = decode(inner, given["o"], rule)
            assert decode(number, inside["w"], rule) == numbers[1], (rule, value, given)
            assert given["e"] == encode(inner, {"w": encode(number, numbers[2], "der")}, "der")
            back = decode(kind, encode(kind, given, rule), rule)
            assert same_value(kind, as_contained(kind, given, carrier(rule)), back, carrier(rule))
