"""Which values a constraint has, clause by clause of X.680 (02/2021) 51: what `admit.violations` is held to.

Each entry is `(clause, module body, type, ((value, verdict), ...))`, the verdict read from the clause and
not from the code: True for a value of the type, False for none, and None where that turns on an element
that BCIR does not evaluate, which the checker says by name. The octets in a value are DER's. A type
stands in the module as it is written there, tags being automatic.
"""

from __future__ import annotations

from decimal import Decimal

from bcir.asn1.codec import NULL, Oid, RelativeOid
from bcir.asn1.constraints import SingleValue
from bcir.asn1.values import BitString

YES, NO, OPEN = True, False, None


def bits(text: str) -> BitString:
    """A bit string from its bits."""
    unused = -len(text) % 8
    octets = int(text + "0" * unused, 2).to_bytes((len(text) + 7) // 8, "big") if text else b""
    return BitString(octets, unused)


#: 51.2: a value of a type with parts, or of a string, is one that is written, whatever its notation was.
SINGLE = (
    (
        "51.2",
        "A ::= OCTET STRING ('0A0B'H | ''H)",
        "A",
        ((b"\x0a\x0b", YES), (b"", YES), (b"\x0a", NO), (b"\x0a\x0b\x00", NO)),
    ),
    (
        "51.2",
        "A ::= BIT STRING ('101'B | 'F0'H)",
        "A",
        ((bits("101"), YES), (bits("11110000"), YES), (bits("1010"), NO), (bits("1111"), NO)),
    ),
    (
        "51.2, 22.7: with named bits, trailing 0 bits make no other value",
        "A ::= BIT STRING { a(0), b(2) } ({a, b} | {})",
        "A",
        ((bits("101"), YES), (bits("101000"), YES), (bits("0"), YES), (bits("1"), NO)),
    ),
    (
        "51.2, 25.12: a component left out has its DEFAULT",
        "A ::= SEQUENCE { a INTEGER, b BOOLEAN DEFAULT TRUE } ({a 1} | {a 2, b FALSE})",
        "A",
        (
            ({"a": 1}, YES),
            ({"a": 1, "b": True}, YES),
            ({"a": 1, "b": False}, NO),
            ({"a": 2}, NO),
            ({"a": 2, "b": False}, YES),
        ),
    ),
    (
        "51.2",
        "A ::= SEQUENCE ({1, 2} | {}) OF INTEGER",
        "A",
        (([1, 2], YES), ([], YES), ([2, 1], NO), ([1], NO), ([1, 2, 2], NO)),
    ),
    (
        "51.2, 28.3: a SET OF has no order, and has as many of each",
        "A ::= SET ({1, 2}) OF INTEGER",
        "A",
        (([1, 2], YES), ([2, 1], YES), ([1, 1, 2], NO), ([1], NO)),
    ),
    (
        "51.2",
        "A ::= CHOICE { x INTEGER, y NULL } (x:5 | y:NULL)",
        "A",
        ((("x", 5), YES), (("x", 6), NO), (("y", NULL), YES)),
    ),
    ("51.2", "A ::= BOOLEAN (TRUE)", "A", ((True, YES), (False, NO))),
    ("51.2", "A ::= NULL (NULL)", "A", ((NULL, YES),)),
    ("51.2", "A ::= NULL (NULL EXCEPT NULL)", "A", ((NULL, NO),)),
    ("51.2", "A ::= ENUMERATED { r, g, b } (r | b)", "A", ((0, YES), (1, NO), (2, YES))),
    (
        "51.2",
        "A ::= OBJECT IDENTIFIER ({1 2 3} | {1 2 4})",
        "A",
        ((Oid((1, 2, 3)), YES), (Oid((1, 2, 4)), YES), (Oid((1, 2)), NO)),
    ),
    (
        "51.2",
        "A ::= RELATIVE-OID ({5 6})",
        "A",
        ((RelativeOid((5, 6)), YES), (RelativeOid((5,)), NO)),
    ),
    ("51.2", 'A ::= IA5String ("ab" | "cd")', "A", (("ab", YES), ("cd", YES), ("abcd", NO))),
    (
        "51.2",
        'A ::= UTCTime ("250101120000Z")',
        "A",
        (("250101120000Z", YES), ("250101120001Z", NO)),
    ),
    ("51.2", 'A ::= DATE ("2025-01-01")', "A", (("2025-01-01", YES), ("2025-01-02", NO))),
    (
        "51.2, 21.5",
        "A ::= REAL (1.5)",
        "A",
        ((Decimal("1.5"), YES), (Decimal("1.25"), NO), (1.5, NO)),
    ),
    (
        "51.2, 21.5: a number of base 2 is none of base 10, in a value too",
        "A ::= SEQUENCE { r REAL } ({r 1.5})",
        "A",
        (({"r": Decimal("1.5")}, YES), ({"r": Decimal("15E-1")}, YES), ({"r": 1.5}, NO)),
    ),
    (
        "50.1, 51.2: an exclusion takes one value away",
        "A ::= SEQUENCE { a INTEGER, b INTEGER OPTIONAL } (ALL EXCEPT {a 0})",
        "A",
        (({"a": 0}, NO), ({"a": 0, "b": 1}, YES), ({"a": 1}, YES)),
    ),
    (
        "51.2: a value in a value",
        "A ::= SEQUENCE { s SEQUENCE OF CHOICE { x INTEGER, y SET OF BOOLEAN } }\n"
        "   ({s {x:1, y:{TRUE, FALSE}}})",
        "A",
        (
            ({"s": [("x", 1), ("y", [True, False])]}, YES),
            ({"s": [("x", 1), ("y", [False, True])]}, YES),
            ({"s": [("y", [True, False]), ("x", 1)]}, NO),
        ),
    ),
)

_CLASS = "KL ::= CLASS { &id INTEGER UNIQUE, &T OPTIONAL }\n"

#: 51.3, 51.6: the values of another type.
TYPES = (
    (
        "52.4: the additions of a contained subtype are none of its values here",
        "S ::= SEQUENCE { a INTEGER OPTIONAL, b INTEGER OPTIONAL }\n"
        "E ::= S (WITH COMPONENTS {a, b ABSENT}, ..., WITH COMPONENTS {a ABSENT, b})\n"
        "A ::= S (E)",
        "A",
        (({"a": 1}, YES), ({"b": 1}, NO), ({}, NO)),
    ),
    (
        "51.3",
        "A ::= SEQUENCE { a INTEGER OPTIONAL, b INTEGER OPTIONAL }\n"
        "B ::= A (WITH COMPONENTS {..., a PRESENT})\nC ::= A (B)\nD ::= A (B | {b 7})",
        "D",
        (({"a": 1}, YES), ({"b": 7}, YES), ({"b": 8}, NO), ({}, NO)),
    ),
    (
        "51.3",
        "A ::= SEQUENCE { a INTEGER OPTIONAL, b INTEGER OPTIONAL }\n"
        "B ::= A (WITH COMPONENTS {..., a PRESENT})\nC ::= A (B)",
        "C",
        (({"a": 1}, YES), ({"a": 1, "b": 7}, YES), ({"b": 7}, NO)),
    ),
    (
        "51.6: the values of an open type that are of the type",
        _CLASS + "A ::= SEQUENCE { v KL.&T (INTEGER (0..5)) }",
        "A",
        (
            ({"v": bytes.fromhex("020103")}, YES),
            ({"v": bytes.fromhex("020109")}, NO),
            ({"v": bytes.fromhex("0101ff")}, NO),
        ),
    ),
    (
        "51.6: NULL is a type there, as 51.3.1 has it be a value elsewhere",
        _CLASS + "A ::= KL.&T (NULL)",
        "A",
        ((bytes.fromhex("0500"), YES), (bytes.fromhex("020100"), NO)),
    ),
    (
        "51.6",
        _CLASS + "A ::= KL.&T (INTEGER | BOOLEAN)",
        "A",
        (
            (bytes.fromhex("020100"), YES),
            (bytes.fromhex("0101ff"), YES),
            (bytes.fromhex("0500"), NO),
        ),
    ),
)

#: 51.8.4: every element.
ELEMENTS = (
    (
        "51.8.4",
        "A ::= SEQUENCE (WITH COMPONENT (0..5)) OF INTEGER",
        "A",
        (([], YES), ([0, 5], YES), ([6], NO), ([0, 1, 2, -1], NO)),
    ),
    (
        "51.8.4, 50.1",
        "A ::= SET (SIZE (1..2) ^ WITH COMPONENT (0..5)) OF INTEGER",
        "A",
        (([], NO), ([3], YES), ([6], NO), ([1, 2, 3], NO)),
    ),
    (
        "51.8.4, 50.1",
        "A ::= SEQUENCE (SIZE (1) | WITH COMPONENT (0..5)) OF INTEGER",
        "A",
        (([6], YES), ([6, 6], NO), ([1, 2], YES), ([], YES)),
    ),
    (
        "51.8.4",
        "A ::= SEQUENCE (WITH COMPONENT (WITH COMPONENT (SIZE (2)))) OF SEQUENCE OF IA5String",
        "A",
        (([[], ["ab"]], YES), ([["abc"]], NO), ([["ab"], ["ab", "a"]], NO)),
    ),
    (
        "50.11: a constraint on what one has left",
        "A ::= SEQUENCE (WITH COMPONENT (0..5)) OF INTEGER\nB ::= A (WITH COMPONENT (3..9))",
        "B",
        (([3, 5], YES), ([6], NO), ([2], NO)),
    ),
    (
        "50.11: the additions of an element's type are gone where it is constrained",
        "C ::= SEQUENCE OF INTEGER (0..5, ..., 9)\nD ::= C (WITH COMPONENT (3..MAX))",
        "D",
        (([3, 5], YES), ([9], NO), ([6], NO), ([2], NO)),
    ),
)

_ABC = "SEQUENCE { a INTEGER OPTIONAL, b INTEGER OPTIONAL, c INTEGER DEFAULT 5, d INTEGER }"
_XYZ = "CHOICE { x INTEGER, y BOOLEAN, z NULL }"

#: 51.8.5 to 51.8.10: every component.
COMPONENTS = (
    (
        "51.8.10.1",
        f"A ::= {_ABC} (WITH COMPONENTS {{..., a PRESENT}})",
        "A",
        (({"a": 1, "d": 1}, YES), ({"b": 1, "d": 1}, NO), ({"a": 1, "b": 1, "d": 1}, YES)),
    ),
    (
        "51.8.10.1",
        f"A ::= {_ABC} (WITH COMPONENTS {{..., a ABSENT}})",
        "A",
        (({"a": 1, "d": 1}, NO), ({"b": 1, "d": 1}, YES), ({"d": 1}, YES)),
    ),
    (
        "51.8.10.1: OPTIONAL leaves it open",
        f"A ::= {_ABC} (WITH COMPONENTS {{..., a (3) OPTIONAL}})",
        "A",
        (({"a": 3, "d": 1}, YES), ({"d": 1}, YES), ({"a": 4, "d": 1}, NO)),
    ),
    (
        "51.8.7: a partial specification says nothing of the others",
        f"A ::= {_ABC} (WITH COMPONENTS {{..., a (3)}})",
        "A",
        (({"a": 3, "d": 1}, YES), ({"d": 1}, YES), ({"a": 4, "d": 1}, NO), ({"b": 1, "d": 1}, YES)),
    ),
    (
        "51.8.7: a full one has every OPTIONAL one it leaves out be absent, and no other",
        f"A ::= {_ABC} (WITH COMPONENTS {{a}})",
        "A",
        (
            ({"a": 1, "d": 1}, YES),
            ({"a": 1, "c": 6, "d": 1}, YES),
            ({"a": 1, "b": 1, "d": 1}, NO),
            ({"d": 1}, NO),
        ),
    ),
    (
        "51.8.10.3: in a full specification no word is PRESENT, and OPTIONAL is a word",
        f"A ::= {_ABC} (WITH COMPONENTS {{a (3), b OPTIONAL, c, d}})",
        "A",
        (
            ({"a": 3, "d": 1}, YES),
            ({"a": 3, "b": 1, "d": 1}, YES),
            ({"b": 1, "d": 1}, NO),
            ({"a": 4, "d": 1}, NO),
        ),
    ),
    (
        "51.8.9, 25.12: a DEFAULT is a value as one that is given",
        f"A ::= {_ABC} (WITH COMPONENTS {{..., c (1..4)}})",
        "A",
        (({"d": 1}, NO), ({"c": 5, "d": 1}, NO), ({"c": 4, "d": 1}, YES)),
    ),
    (
        "51.8.9, 25.12",
        f"A ::= {_ABC} (WITH COMPONENTS {{..., c (5)}})",
        "A",
        (({"d": 1}, YES), ({"c": 5, "d": 1}, YES), ({"c": 4, "d": 1}, NO)),
    ),
    (
        "51.8.6: a SET's list has any order",
        "A ::= SET { a INTEGER OPTIONAL, b INTEGER OPTIONAL } (WITH COMPONENTS {b (1), a ABSENT})",
        "A",
        (({"b": 1}, YES), ({"b": 2}, NO), ({"a": 1, "b": 1}, NO), ({}, NO)),
    ),
    (
        "51.8.10.2",
        f"A ::= {_XYZ} (WITH COMPONENTS {{..., x PRESENT}})",
        "A",
        ((("x", 1), YES), (("y", True), NO), (("z", NULL), NO)),
    ),
    (
        "51.8.10.2",
        f"A ::= {_XYZ} (WITH COMPONENTS {{..., x ABSENT}})",
        "A",
        ((("x", 1), NO), (("y", True), YES), (("z", NULL), YES)),
    ),
    (
        "51.8.7: of a CHOICE a full specification has the others be absent",
        f"A ::= {_XYZ} (WITH COMPONENTS {{x, z}})",
        "A",
        ((("x", 1), YES), (("y", True), NO), (("z", NULL), YES)),
    ),
    (
        "51.8.10.3: and says of those it has only what it says",
        f"A ::= {_XYZ} (WITH COMPONENTS {{x (1), y (TRUE)}})",
        "A",
        ((("x", 1), YES), (("x", 2), NO), (("y", True), YES), (("y", False), NO)),
    ),
    (
        "51.8.9: what constrains the value of an alternative says nothing where another is chosen",
        f"A ::= {_XYZ} (WITH COMPONENTS {{..., x (1)}})",
        "A",
        ((("x", 1), YES), (("x", 2), NO), (("y", False), YES)),
    ),
    (
        "51.8.9: at any depth",
        f"C ::= {_XYZ}\nS ::= SEQUENCE {{ c C, l SEQUENCE OF S OPTIONAL }}\n"
        "A ::= S (WITH COMPONENTS {c (WITH COMPONENTS {x (1..3)}), l (SIZE (1) ^ WITH COMPONENT "
        "(WITH COMPONENTS {c (WITH COMPONENTS {..., x ABSENT})}))})",
        "A",
        (
            ({"c": ("x", 1), "l": [{"c": ("y", True)}]}, YES),
            ({"c": ("x", 1), "l": [{"c": ("x", 1)}]}, NO),
            ({"c": ("y", True), "l": [{"c": ("y", True)}]}, NO),
            ({"c": ("x", 1), "l": [{"c": ("z", NULL), "l": []}]}, NO),
            ({"c": ("x", 1)}, NO),
        ),
    ),
    (
        "51.8.7, 25.1: an extension addition that is not marked OPTIONAL is constrained to nothing",
        "A ::= SEQUENCE { a INTEGER OPTIONAL, ..., b INTEGER, [[ c INTEGER, d INTEGER OPTIONAL ]] }\n"
        "   (WITH COMPONENTS {a})",
        "A",
        (
            ({"a": 1}, YES),
            ({"a": 1, "b": 1}, YES),
            ({"a": 1, "b": 1, "c": 1}, YES),
            ({"a": 1, "b": 1, "c": 1, "d": 1}, NO),
            ({"b": 1}, NO),
        ),
    ),
    (
        "51.8.10.1: one of a version bracket",
        "A ::= SEQUENCE { a INTEGER, ..., [[ c INTEGER, d INTEGER OPTIONAL ]] }\n"
        "   (WITH COMPONENTS {..., c (7), d PRESENT})",
        "A",
        (
            ({"a": 1, "c": 7, "d": 1}, YES),
            ({"a": 1, "c": 7}, NO),
            ({"a": 1, "c": 8, "d": 1}, NO),
            ({"a": 1}, NO),
        ),
    ),
    (
        "50.11: each on what the one before it left",
        f"T ::= {_ABC}\nU ::= T (WITH COMPONENTS {{..., a (1..5)}})\n"
        "A ::= U (WITH COMPONENTS {..., a (4..9) PRESENT}) (WITH COMPONENTS {..., b ABSENT})",
        "A",
        (
            ({"a": 4, "d": 1}, YES),
            ({"a": 6, "d": 1}, NO),
            ({"d": 1}, NO),
            ({"a": 4, "b": 1, "d": 1}, NO),
        ),
    ),
    (
        "50.11: the additions of a component's constraint are gone where it is constrained",
        "T ::= SEQUENCE { a INTEGER (0..10, ..., 20) }\nA ::= T (WITH COMPONENTS {a (5..MAX)})",
        "A",
        (({"a": 7}, YES), ({"a": 20}, NO), ({"a": 11}, NO), ({"a": 4}, NO)),
    ),
    (
        "50.8: its own additions are its values",
        f"A ::= {_ABC} (WITH COMPONENTS {{..., a PRESENT}}, ..., WITH COMPONENTS {{..., b (1) PRESENT}})",
        "A",
        (({"a": 1, "d": 1}, YES), ({"b": 1, "d": 1}, YES), ({"b": 2, "d": 1}, NO), ({"d": 1}, NO)),
    ),
    (
        "50.1: a union",
        f"A ::= {_ABC} (WITH COMPONENTS {{a (1), d}} | WITH COMPONENTS {{b (2), d (3)}})",
        "A",
        (
            ({"a": 1, "d": 9}, YES),
            ({"b": 2, "d": 3}, YES),
            ({"a": 1, "b": 2, "d": 3}, NO),
            ({"b": 2, "d": 9}, NO),
        ),
    ),
    (
        "50.1: an exclusion",
        f"A ::= {_ABC} (ALL EXCEPT WITH COMPONENTS {{..., a PRESENT, b PRESENT}})",
        "A",
        (({"a": 1, "d": 1}, YES), ({"b": 1, "d": 1}, YES), ({"a": 1, "b": 1, "d": 1}, NO)),
    ),
    (
        "50.1, 51.2: an intersection with a value",
        f"A ::= {_ABC} ((WITH COMPONENTS {{..., a PRESENT}} ^ ({{a 1, d 1}} | {{d 1}})))",
        "A",
        (({"a": 1, "d": 1}, YES), ({"d": 1}, NO), ({"a": 1, "c": 5, "d": 1}, YES)),
    ),
    (
        "51.8.9: a type of its own name in itself",
        "T ::= SEQUENCE { n INTEGER, next T OPTIONAL }\n"
        "A ::= T (WITH COMPONENTS {n (1), next (WITH COMPONENTS {n (2), next ABSENT})})",
        "A",
        (
            ({"n": 1, "next": {"n": 2}}, YES),
            ({"n": 1, "next": {"n": 2, "next": {"n": 3}}}, NO),
            ({"n": 1, "next": {"n": 3}}, NO),
            ({"n": 1}, NO),
        ),
    ),
    (
        "51.8.9: and on itself",
        "A ::= SEQUENCE { n INTEGER, next A (WITH COMPONENTS {..., n (1..3)}) OPTIONAL }",
        "A",
        (
            ({"n": 9, "next": {"n": 1}}, YES),
            ({"n": 9, "next": {"n": 1, "next": {"n": 3}}}, YES),
            ({"n": 9, "next": {"n": 4}}, NO),
            ({"n": 9, "next": {"n": 1, "next": {"n": 4}}}, NO),
        ),
    ),
    (
        "X.682 9: a user-defined constraint is a comment",
        f"A ::= {_ABC} (WITH COMPONENTS {{..., a (CONSTRAINED BY {{}}) PRESENT}})",
        "A",
        (({"a": 1, "d": 1}, YES), ({"d": 1}, NO)),
    ),
    (
        "X.682 11.4",
        "A ::= SEQUENCE { o OCTET STRING, b BIT STRING OPTIONAL }\n"
        "   (WITH COMPONENTS {o (CONTAINING INTEGER (0..5)), b (CONTAINING BOOLEAN) OPTIONAL})",
        "A",
        (
            ({"o": bytes.fromhex("020105")}, YES),
            ({"o": bytes.fromhex("020106")}, NO),
            ({"o": bytes.fromhex("0101ff")}, NO),
            ({"o": b""}, NO),
            ({"o": bytes.fromhex("020105"), "b": BitString(bytes.fromhex("0101ff"))}, YES),
            ({"o": bytes.fromhex("020105"), "b": BitString(bytes.fromhex("0500"))}, NO),
            ({"o": bytes.fromhex("020105"), "b": bits("1")}, NO),
        ),
    ),
    (
        "X.682 11.6: by the rules it names, DER here and unaligned canonical PER",
        "A ::= SEQUENCE { o OCTET STRING, p OCTET STRING } (WITH COMPONENTS {\n"
        "   o (CONTAINING BOOLEAN ENCODED BY {2 1 2 1}),\n"
        "   p (CONTAINING BOOLEAN ENCODED BY {2 1 3 1 1})})",
        "A",
        (
            ({"o": bytes.fromhex("0101ff"), "p": b"\x80"}, YES),
            ({"o": bytes.fromhex("0101ff"), "p": bytes.fromhex("0101ff")}, NO),
            ({"o": b"\x80", "p": b"\x80"}, NO),
        ),
    ),
)

#: An element that BCIR does not evaluate, and what does not turn on it.
#: The DER octets of a `SEQUENCE { n INTEGER (0..9) }` and of a BOOLEAN.
_TWO, _TRUE = b"\x30\x03\x80\x01\x05", b"\x01\x01\xff"


def _instances(*octets: bytes) -> dict:
    """A value whose strings hold `octets`, two for each of the two instances."""
    held = [{"o": each} for each in octets]
    return {
        "a": {"u": {"x": held[0]}, "v": held[1]},
        "b": {"u": {"x": held[2]}, "v": held[3]},
    }


#: Inner type constraints that an actual parameter writes, by the type each instance has in it (X.683 9.7).
INSTANCES = (
    (
        "X.683 9.7, X.682 11: two instances told by the type a string contains",
        "Rec ::= SEQUENCE { o OCTET STRING, b BOOLEAN OPTIONAL }\nTwo ::= SEQUENCE { n INTEGER (0..9) }\n"
        "U {X} ::= SEQUENCE { x X }\nT {Rec : Set} ::= SEQUENCE { u U {Set}, v Rec (Set) }\n"
        "A ::= SEQUENCE {\n  a T {{WITH COMPONENTS {..., o (CONTAINING Two)}}},\n"
        "  b T {{WITH COMPONENTS {..., o (CONTAINING BOOLEAN)}}} }",
        "A",
        (
            (_instances(_TWO, _TWO, _TRUE, _TRUE), YES),
            (_instances(_TRUE, _TWO, _TRUE, _TRUE), NO),
            (_instances(_TWO, _TRUE, _TRUE, _TRUE), NO),
            (_instances(_TWO, _TWO, _TWO, _TRUE), NO),
            (_instances(_TWO, _TWO, _TRUE, _TWO), NO),
        ),
    ),
    (
        "X.683 9.7, 51.6: two instances told by the type an open type has",
        "KLS ::= CLASS { &Type }\nRec ::= SEQUENCE { a KLS.&Type, b BOOLEAN OPTIONAL }\n"
        "W {Rec : Set} ::= Rec (Set)\nV {Y} ::= W {{WITH COMPONENTS {..., a (Y)}}}\n"
        "A ::= SEQUENCE { i V {INTEGER}, j V {BOOLEAN}, k W {{WITH COMPONENTS {..., a (NULL)}}} }",
        "A",
        (
            ({"i": {"a": b"\x02\x01\x05"}, "j": {"a": _TRUE}, "k": {"a": b"\x05\x00"}}, YES),
            ({"i": {"a": _TRUE}, "j": {"a": _TRUE}, "k": {"a": b"\x05\x00"}}, NO),
            (
                {"i": {"a": b"\x02\x01\x05"}, "j": {"a": b"\x02\x01\x05"}, "k": {"a": b"\x05\x00"}},
                NO,
            ),
            ({"i": {"a": b"\x02\x01\x05"}, "j": {"a": _TRUE}, "k": {"a": _TRUE}}, NO),
        ),
    ),
)

UNEVALUATED = (
    (
        "51.9",
        'A ::= IA5String (PATTERN "a*" ^ SIZE (1..3))',
        "A",
        (("aa", OPEN), ("aaaa", NO), ("", NO)),
    ),
    (
        "51.9",
        'A ::= SEQUENCE { s IA5String, n INTEGER } (WITH COMPONENTS {s (PATTERN "a*"), n (1..3)})',
        "A",
        (({"s": "a", "n": 1}, OPEN), ({"s": "a", "n": 4}, NO)),
    ),
    (
        "51.9",
        'A ::= SEQUENCE (WITH COMPONENT (PATTERN "a*")) OF IA5String',
        "A",
        (([], YES), (["a"], OPEN)),
    ),
    (
        "51.9: what an exclusion takes away is not known either",
        'A ::= SEQUENCE { s IA5String OPTIONAL } (ALL EXCEPT WITH COMPONENTS {s (PATTERN "a*")})',
        "A",
        (({}, YES), ({"s": "a"}, OPEN)),
    ),
    (
        "51.9, 50.11: before another constraint",
        'A ::= IA5String (PATTERN "a*") ("aa" | "b")',
        "A",
        (("aa", OPEN), ("c", NO)),
    ),
    (
        "51.9, X.681 15.8: in the value set of an object",
        "KV ::= CLASS { &V IA5String }\n"
        'Any KV ::= {{&V {PATTERN "a*" ^ SIZE (1..3)}}}\nA ::= KV.&V ({Any})',
        "A",
        (("aa", OPEN), ("aaaa", NO)),
    ),
    (
        "51.9, 51.6: in the type of an open type",
        _CLASS + 'A ::= KL.&T (IA5String (PATTERN "a*"))',
        "A",
        ((bytes.fromhex("160161"), OPEN), (bytes.fromhex("020100"), NO)),
    ),
)

#: Values of each type that a constraint may hold, for the text of that constraint: (type, values).
WRITTEN = (
    ("BOOLEAN", (True, False)),
    ("INTEGER", (0, -5, 10**40)),
    ("ENUMERATED { a, b(-4) }", (0, -4)),
    ("NULL", (NULL,)),
    (
        "REAL",
        (
            1.5,
            Decimal("1.5"),
            -0.0,
            0.0,
            5e-324,
            Decimal("3E-400"),
            float("inf"),
            float("-inf"),
            float("nan"),
        ),
    ),
    ("BIT STRING", (bits(""), bits("1"), bits("00000000"), bits("111100001"))),
    ("OCTET STRING", (b"", b"\x00", b"\xffa")),
    ("OBJECT IDENTIFIER", (Oid((1, 2, 3)), Oid((2, 999, 10**30)))),
    ("RELATIVE-OID", (RelativeOid((5,)), RelativeOid((0, 1)))),
    ("DATE", ("2026-12-27",)),
    ("OID-IRI", ("/ISO/Registration-Authority",)),
    # 12.14.1, 41.8: a cstring doubles its quotation marks, and has no control character: each is a cell of its own
    (
        "IA5String",
        ("", "abc", " a  b ", '"', 'a""b"', "\t", "\n", "a\r\nb", "\x00\x7f", '"\x1b"', "{0,9}"),
    ),
    ("UTF8String", ("", "\u00e9\u20ac", "\U0001d11e\n", "\x85a", "\u2028", "\u00a0 \u3000")),
    ("BMPString", ("\u00e9\u20ac", "\t\ufffd")),
    ("UniversalString", ("\U0010ffff\x00",)),
    ("VisibleString", ("~ a",)),
    ("SEQUENCE OF INTEGER", ([], [1], [3, -2, 3])),
    ("SET OF IA5String", ([], ["b", "", "a\n"])),
    (
        "SEQUENCE { a INTEGER OPTIONAL, b SET OF BOOLEAN OPTIONAL }",
        ({}, {"a": 1}, {"a": -1, "b": [True, False]}),
    ),
    (
        "CHOICE { a NULL, b OCTET STRING, c SEQUENCE { d REAL, e BIT STRING } }",
        (("a", NULL), ("b", b"\x01"), ("c", {"d": 0.5, "e": bits("101")})),
    ),
)

#: 50.4 to 50.11 and 51.7: strings, by their characters and their sizes, and what an extension marker is behind.
STRINGS = (
    (
        "50.5: a root without the root that is taken away, and all without all",
        "A ::= IA5String (SIZE (1..5) EXCEPT SIZE (2, ..., 3))",
        "A",
        (("a", YES), ("ab", NO), ("abc", YES), ("abcd", YES), ("", NO)),
    ),
    (
        "50.5: and what the additions before EXCEPT leave",
        "A ::= IA5String (SIZE (1..2, ..., 3) EXCEPT SIZE (1))",
        "A",
        (("a", NO), ("ab", YES), ("abc", YES), ("abcd", NO)),
    ),
    (
        "50.5",
        "A ::= IA5String (ALL EXCEPT SIZE (2..3, ..., 1))",
        "A",
        (("a", YES), ("ab", NO), ("abc", NO), ("", YES)),
    ),
    (
        "50.5, 50.11: the additions of what is before EXCEPT are gone where another constraint is on it",
        "A ::= INTEGER (1..9, ..., 20) (ALL EXCEPT (3..5))",
        "A",
        ((2, YES), (4, NO), (9, YES), (20, NO)),
    ),
    (
        "50.5: FROM",
        'A ::= IA5String (ALL EXCEPT FROM ("a", ..., "b"))',
        "A",
        (("", NO), ("aa", NO), ("b", YES), ("ab", YES)),
    ),
    (
        "51.7: the characters of what a contained type has, and none of its sizes",
        'A ::= IA5String (FROM ("a".."f") ^ SIZE (1))\nB ::= IA5String (FROM (A | "1"))',
        "B",
        (("abc1", YES), ("g", NO), ("", YES), ("11", YES)),
    ),
    (
        "51.7: a string has its characters wherever it is named",
        'A ::= IA5String ("ab" | "c")\nB ::= IA5String (FROM (A | "x".."z"))',
        "B",
        (("cab", YES), ("zzz", YES), ("d", NO), ("abz", YES)),
    ),
    (
        "51.7, 51.3: those that two types share",
        'A ::= IA5String (FROM ("1".."f"))\nB ::= NumericString (FROM (A))',
        "B",
        (("190", NO), ("19", YES), ("1 9", NO)),
    ),
    (
        "51.7, 51.3: written as one string",
        'A ::= IA5String (FROM ("abc123"))\nB ::= NumericString (FROM (A | "9"))',
        "B",
        (("3219", YES), ("4", NO)),
    ),
    (
        "51.7: one character that is taken away",
        'A ::= IA5String (FROM ("a".."e" EXCEPT ("b" | "d")))',
        "A",
        (("ace", YES), ("b", NO), ("aaad", NO)),
    ),
    (
        "51.7: strings of one size share a character by a string of one",
        'A ::= IA5String (FROM ("a".."d" ^ SIZE (1..3)) ^ SIZE (0..2))',
        "A",
        (("ad", YES), ("e", NO), ("abc", NO)),
    ),
    (
        "51.7: where none has that size they may share no string, and what they share is not known",
        'A ::= IA5String (FROM (("a".."d" ^ SIZE (2, ..., 3)) | "x"))',
        "A",
        (("x", YES), ("a", OPEN), ("e", NO)),
    ),
    (
        "51.7: what two longer strings share is not known by their characters",
        'A ::= IA5String (FROM (("ab" ^ "abc") | "z"))',
        "A",
        (("z", YES), ("a", OPEN), ("c", NO)),
    ),
    (
        "51.7: every character of a type that has no constraint",
        "A ::= VisibleString (FROM (VisibleString) ^ SIZE (1))",
        "A",
        (("~", YES), ("~~", NO), ("", NO)),
    ),
    (
        "51.7: an exclusion in an intersection",
        'A ::= IA5String (FROM (("a".."e" EXCEPT "b") ^ "a".."d"))',
        "A",
        (("acd", YES), ("b", NO), ("e", NO)),
    ),
    (
        "51.7, 51.5: a size of no character",
        'A ::= IA5String (FROM (SIZE (0) | "a"))',
        "A",
        (("aa", YES), ("b", NO), ("", YES)),
    ),
    (
        "51.7, 51.5: nor has a size that a later version may add",
        'A ::= IA5String (FROM (SIZE (0, ...) | "a"))',
        "A",
        (("aa", YES), ("b", NO), ("", YES)),
    ),
    (
        "51.7, 51.5: one that this version adds has each",
        'A ::= IA5String (FROM (SIZE (0, ..., 1) | "a"))',
        "A",
        (("aa", YES), ("b", YES), ("", YES)),
    ),
    (
        "C.6.2: a type may share the empty string alone",
        'B ::= IA5String (FROM ("b"))\nA ::= IA5String (FROM ("a")) (B | "a")',
        "A",
        (("", YES), ("a", YES), ("b", NO), ("aa", NO)),
    ),
    (
        "51.5: of a bit string the size is its bits, and of a string of octets its octets",
        "A ::= BIT STRING (SIZE (2) | '1'B)\nB ::= SEQUENCE { a A, b OCTET STRING (SIZE (2)) }",
        "B",
        (
            ({"a": bits("10"), "b": b"\x00\x00"}, YES),
            ({"a": bits("1"), "b": b"\x00\x00"}, YES),
            ({"a": bits("0"), "b": b"\x00\x00"}, NO),
            ({"a": bits("10000000"), "b": b"\x00\x00"}, NO),
            ({"a": bits("10"), "b": b"\x00"}, NO),
        ),
    ),
)

#: 51.4.4: MIN and MAX are the ends of what the constraints before leave the type, and an open one leaves its end out.
RANGES = (
    (
        "51.4.4",
        "A ::= INTEGER (0..10) (MIN<..5)",
        "A",
        ((0, NO), (1, YES), (5, YES), (6, NO), (-1, NO)),
    ),
    ("51.4.4", "A ::= INTEGER (0..10) (5..<MAX)", "A", ((4, NO), (5, YES), (9, YES), (10, NO))),
    ("51.4.4", "A ::= INTEGER (0..10) (MIN..5)", "A", ((0, YES), (5, YES), (6, NO), (-1, NO))),
    (
        "51.4.4: of an exclusion",
        "A ::= INTEGER (0..10 EXCEPT 0) (MIN<..5)",
        "A",
        ((0, NO), (1, NO), (2, YES), (5, YES)),
    ),
    (
        "51.4.4: of what an exclusion leaves of every integer",
        "A ::= INTEGER (ALL EXCEPT (MIN..5)) (MIN<..10)",
        "A",
        ((5, NO), (6, NO), (7, YES), (10, YES), (11, NO)),
    ),
    (
        "51.4.4: and of its greatest",
        "A ::= INTEGER (ALL EXCEPT (5..MAX)) (0..<MAX)",
        "A",
        ((-1, NO), (0, YES), (3, YES), (4, NO), (5, NO)),
    ),
    (
        "51.4.4: of a union",
        "A ::= INTEGER (-5 | 3..7) (MIN<..<MAX)",
        "A",
        ((-5, NO), (3, YES), (6, YES), (7, NO)),
    ),
    (
        "51.4.4, 50.11: of an extension root",
        "A ::= INTEGER (0..5, ..., 6..9) (MIN<..<MAX)",
        "A",
        ((0, NO), (1, YES), (4, YES), (5, NO), (8, NO)),
    ),
    (
        "51.4.4: no INTEGER is the least of all",
        "A ::= INTEGER (MIN<..5)",
        "A",
        ((-(10**30), YES), (5, YES), (6, NO)),
    ),
    (
        "51.4.4, 51.5.3: no size is below 0",
        "A ::= IA5String (SIZE (MIN<..3))",
        "A",
        (("", NO), ("a", YES), ("abc", YES), ("abcd", NO)),
    ),
    (
        "51.5.3, 51.3: what a contained subtype has below 0 is no size",
        "N ::= INTEGER (-1..2)\nA ::= IA5String (SIZE (N))",
        "A",
        (("", YES), ("ab", YES), ("abc", NO)),
    ),
    (
        "51.5.3, 51.3",
        "N ::= INTEGER (-5..-1 | 2)\nA ::= IA5String (SIZE (N, ..., 4))",
        "A",
        (("", NO), ("ab", YES), ("abc", NO), ("abcd", YES)),
    ),
    (
        "51.5.3, 51.3",
        "N ::= INTEGER (-1..2)\nA ::= IA5String (SIZE (ALL EXCEPT N))",
        "A",
        (("", NO), ("ab", NO), ("abc", YES)),
    ),
    (
        "51.4.4, 51.7: the first character of the type",
        'A ::= VisibleString (FROM (MIN.."Z"))',
        "A",
        ((" Z", YES), ("a", NO), ("", YES)),
    ),
    (
        "51.4.4, 51.7: the last one",
        'A ::= IA5String (FROM ("a"..MAX))',
        "A",
        (("a\x7f", YES), ("`", NO)),
    ),
    ("51.4.4, 51.7", "A ::= NumericString (FROM (MIN<..MAX))", "A", (("09", YES), (" ", NO))),
    (
        "51.4.4, 51.7: of the characters that a FROM before leaves",
        'A ::= IA5String (FROM ("a".."f")) (FROM (MIN<..<MAX))',
        "A",
        (("be", YES), ("a", NO), ("f", NO), ("", YES)),
    ),
    (
        "51.4.4, 51.7: on both sides of a marker",
        'A ::= PrintableString (FROM (MIN.."9", ..., "a"..MAX))',
        "A",
        ((" 9", YES), ("az", YES), ("9z", YES), ("A", NO), (":", NO)),
    ),
    (
        "51.4.4, 51.7: behind EXCEPT",
        'A ::= IA5String (FROM ("a"..MAX EXCEPT (MIN.."z")))',
        "A",
        (("{}", YES), ("z", NO), ("a", NO), ("\x00", NO)),
    ),
)

#: 51.3 between two string types: the strings that are of both.
STRING_TYPES = (
    ("51.3", "A ::= IA5String (NumericString)", "A", (("19 ", YES), ("a", NO), ("", YES))),
    ("51.3", "A ::= IA5String (PrintableString)", "A", (("aZ'?", YES), ("*", NO), ("@", NO))),
    ("51.3", "A ::= UTF8String (VisibleString)", "A", (("~ a", YES), ("\u00e9", NO), ("\n", NO))),
    ("51.3", "A ::= BMPString (IA5String)", "A", (("\n", YES), ("\u00e9", NO))),
    ("51.3: of the wider type", "A ::= NumericString (IA5String)", "A", (("1 2", YES), ("", YES))),
    (
        "51.3: the characters of the one and its sizes",
        "N ::= NumericString (SIZE (2))\nA ::= VisibleString (N)",
        "A",
        (("12", YES), ("1", NO), ("ab", NO)),
    ),
    (
        "51.3, 50.1",
        'N ::= NumericString (SIZE (2))\nA ::= VisibleString (N | "x")',
        "A",
        (("12", YES), ("x", YES), ("1", NO), ("xx", NO)),
    ),
    (
        "51.3, 50.5",
        "N ::= NumericString (SIZE (2))\nA ::= VisibleString (SIZE (1..2) EXCEPT N)",
        "A",
        (("12", NO), ("1", YES), ("ab", YES), ("abc", NO)),
    ),
    (
        "51.3, 51.7",
        'A ::= IA5String (FROM (NumericString | "a".."c"))',
        "A",
        (("1 a", YES), ("d", NO)),
    ),
)

_THREE = (
    "KL ::= CLASS { &id INTEGER UNIQUE, &k INTEGER, &T }\n"
    "S KL ::= {{&id 1, &k 10, &T INTEGER} | {&id 2, &k 20, &T BOOLEAN} | {&id 3, &k 30, &T NULL}}\n"
)
_BESIDE = (
    "A ::= SEQUENCE { id KL.&id ({S}) OPTIONAL,\n"
    "  h SEQUENCE { k KL.&k ({S}), v KL.&T ({S}{@id,@.k}) OPTIONAL } }\n"
)
_FIVE, _TRUTH, _NULL = (bytes.fromhex(octets) for octets in ("020105", "0101ff", "0500"))

#: What is said both by the row of a table, of components that it relates (X.682 10.7), and by a constraint on them.
RELATED = (
    (
        "51.6: of an open type whose type a table tells",
        _THREE + "Five ::= INTEGER (0..5)\n"
        "A ::= SEQUENCE { id KL.&id ({S}), v KL.&T ({S}{@id}) (Five | NULL) }",
        "A",
        (
            ({"id": 1, "v": _FIVE}, YES),
            ({"id": 1, "v": bytes.fromhex("020109")}, NO),
            ({"id": 2, "v": _TRUTH}, NO),
            ({"id": 3, "v": _NULL}, YES),
            ({"id": 3, "v": _FIVE}, NO),
        ),
    ),
    (
        "51.6: of a type with parts, under a constraint of the open type's own",
        "KL ::= CLASS { &id INTEGER UNIQUE, &T }\nTwo ::= SEQUENCE { a INTEGER, b NULL OPTIONAL }\n"
        "S KL ::= {{&id 1, &T Two} | {&id 2, &T BOOLEAN} | {&id 3, &T SEQUENCE OF INTEGER}}\n"
        "Small ::= Two (WITH COMPONENTS {..., a (0..5), b ABSENT})\n"
        "A ::= SEQUENCE { id KL.&id ({S}), v KL.&T ({S}{@id}) (Small) }",
        "A",
        (
            ({"id": 1, "v": bytes.fromhex("3003800105")}, YES),
            ({"id": 1, "v": bytes.fromhex("3003800109")}, NO),
            ({"id": 1, "v": bytes.fromhex("30058001058100")}, NO),
            ({"id": 2, "v": _TRUTH}, NO),
        ),
    ),
    (
        "51.6, X.682 10.6: of one whose table tells several",
        _THREE + "A ::= KL.&T ({S}) (BOOLEAN | INTEGER (0..5))",
        "A",
        ((_FIVE, YES), (_TRUTH, YES), (_NULL, NO), (bytes.fromhex("020109"), NO)),
    ),
    (
        "51.2: a single value with a component that a relation is with",
        _THREE + "H ::= SEQUENCE { id KL.&id ({S}) } ({id 1} | {id 2})\n"
        "A ::= SEQUENCE { h H, v KL.&T ({S}{@h.id}) }",
        "A",
        (
            ({"h": {"id": 1}, "v": _FIVE}, YES),
            ({"h": {"id": 2}, "v": _TRUTH}, YES),
            ({"h": {"id": 3}, "v": _NULL}, NO),
            ({"h": {"id": 1}, "v": _TRUTH}, NO),
        ),
    ),
    (
        "51.8.5",
        _THREE + "A ::= SEQUENCE { id KL.&id ({S}) OPTIONAL, v KL.&T ({S}{@id}) OPTIONAL }\n"
        "  (WITH COMPONENTS {..., id (2..3), v PRESENT})",
        "A",
        (
            ({"id": 2, "v": _TRUTH}, YES),
            ({"id": 3, "v": _NULL}, YES),
            ({"id": 1, "v": _FIVE}, NO),
            ({"id": 2}, NO),
        ),
    ),
    (
        "51.8.5: further in",
        _THREE + "H ::= SEQUENCE { id KL.&id ({S}), n INTEGER } (WITH COMPONENTS {..., id (3)})\n"
        "A ::= SEQUENCE { h H, v KL.&T ({S}{@h.id}) }",
        "A",
        (({"h": {"id": 3, "n": 5}, "v": _NULL}, YES), ({"h": {"id": 1, "n": 5}, "v": _FIVE}, NO)),
    ),
    (
        "51.8.10.1, X.682 10.18: the component that a relation is with is to be absent",
        _THREE + "A ::= SEQUENCE { id KL.&id ({S}) OPTIONAL, v KL.&T ({S}{@id}) OPTIONAL }\n"
        "  (WITH COMPONENTS {..., id ABSENT})",
        "A",
        (({}, YES), ({"id": 1, "v": _FIVE}, NO), ({"v": _FIVE}, NO)),
    ),
    (
        "51.8.10.1, X.682 10.18: further in",
        _THREE + "H ::= SEQUENCE { id KL.&id ({S}) OPTIONAL, n INTEGER }\n"
        "  (WITH COMPONENTS {..., id ABSENT})\n"
        "A ::= SEQUENCE { h H, v KL.&T ({S}{@h.id}) OPTIONAL }",
        "A",
        (
            ({"h": {"n": 5}}, YES),
            ({"h": {"n": 5, "id": 1}, "v": _FIVE}, NO),
            ({"h": {"n": 5}, "v": _FIVE}, NO),
        ),
    ),
    (
        "51.8.10.2, X.682 10.18: the alternative is",
        _THREE + "H ::= CHOICE { id KL.&id ({S}), n NULL } (WITH COMPONENTS {..., id ABSENT})\n"
        "A ::= SEQUENCE { h H, v KL.&T ({S}{@h.id}) OPTIONAL }",
        "A",
        (
            ({"h": ("n", NULL)}, YES),
            ({"h": ("id", 1), "v": _FIVE}, NO),
            ({"h": ("n", NULL), "v": _NULL}, NO),
        ),
    ),
    (
        "X.682 10.7, 10.18: with a component further out that is to be absent, and one beside it",
        _THREE + _BESIDE + "  (WITH COMPONENTS {..., id ABSENT})",
        "A",
        (
            ({"h": {"k": 20}}, YES),
            ({"h": {"k": 10, "v": _FIVE}}, NO),
            ({"id": 1, "h": {"k": 10, "v": _FIVE}}, NO),
        ),
    ),
    (
        "X.682 10.7, 10.18: with one further out that may be absent, and one beside it",
        _THREE + _BESIDE,
        "A",
        (
            ({"id": 1, "h": {"k": 10, "v": _FIVE}}, YES),
            ({"h": {"k": 20}}, YES),
            ({"id": 1, "h": {"k": 20, "v": _FIVE}}, NO),
            ({"h": {"k": 10, "v": _FIVE}}, NO),
        ),
    ),
    (
        "X.682 10.7: with a component that is related to another where it stands",
        _THREE + "A ::= SEQUENCE { h SEQUENCE { k KL.&k ({S}{@.j}), j KL.&id ({S}) },\n"
        "  v KL.&T ({S}{@h.k}) }",
        "A",
        (
            ({"h": {"k": 10, "j": 1}, "v": _FIVE}, YES),
            ({"h": {"k": 10, "j": 2}, "v": _FIVE}, NO),
            ({"h": {"k": 20, "j": 2}, "v": _FIVE}, NO),
        ),
    ),
)

TABLES = {
    "single values": SINGLE,
    "types": TYPES,
    "ranges": RANGES,
    "strings": STRINGS,
    "string types": STRING_TYPES,
    "elements": ELEMENTS,
    "components": COMPONENTS,
    "related": RELATED,
    "instances": INSTANCES,
    "unevaluated": UNEVALUATED,
}


def module(body: str) -> str:
    return f"M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n{body}\nEND"


def verdicts():
    """Every entry with the number it has in its table: (label, module text, type, values)."""
    for name, table in TABLES.items():
        for at, (clause, body, root, values) in enumerate(table, 1):
            yield f"{name} {at} ({clause})", module(body), root, values


def written():
    """Each type of `WRITTEN` in a module of its own, with a subtype for each value that is written by the text of a
    constraint which holds it: (type, module text, values)."""
    for kind, values in WRITTEN:
        subtypes = "\n".join(f"T{at} ::= T {SingleValue(value)}" for at, value in enumerate(values))
        yield kind, module(f"T ::= {kind}\n{subtypes}"), values


def modules() -> list[tuple[str, str]]:
    """The modules of both, by name, for a parity test."""
    return [(label, text) for label, text, *_ in verdicts()] + [
        (f"written: {kind}", text) for kind, text, _ in written()
    ]
