"""A rule holds a value to all that it sees of its type's constraint, when it writes and when it reads.

What a rule sees of a constraint shapes its encodings: the bounds, sizes and alphabets of X.691 10.3, the bounds and sizes
of X.696 8.2, a BIT STRING's sizes and a REAL's base in X.697 7.2, and in XML a REAL's base (X.680 21.8). A value outside of
that has no encoding. An encoder that wrote one would write what a decoder of the type refuses, its own among them; a
decoder that read one would give a value that cannot be written again. To the rest of a constraint only the checker
(`bcir.asn1.admit`) holds a value: a rule that does not see it writes the value as it would without the constraint.
"""

from __future__ import annotations

import os
import random
from decimal import Decimal

from bcir.asn1 import gser, tool
from bcir.asn1.admit import violations
from bcir.asn1.codec import Oid
from bcir.asn1.generate import random_value
from bcir.asn1.tags import Asn1Error
from bcir.frontends.asn1 import compile_module
from bcir.tests.test_asn1_x682_codecs import bits_of

_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"

PER, OER, JER, XER = (
    ("uper", "aper", "buper", "baper"),
    ("coer", "boer"),
    ("cjer", "jer"),
    ("cxer", "xer"),
)
#: BER has a decoder alone here, and GSER is none of the tool's rules.
_RULES = ("der", *PER, *OER, *JER, *XER, "gser")
_NUMBER = "WITH COMPONENTS { mantissa (-99..99), base (%s), exponent (-9..9) }"

#: A type, the constraint on it, values outside of the constraint, and the rules that see it.
_SEEN = (
    ("OCTET STRING", "(SIZE (2..4))", (b"K", b"KLMNO"), (*PER, *OER)),
    ("OCTET STRING", "(SIZE (2..MAX))", (b"", b"K"), (*PER, *OER)),
    ("OCTET STRING", "(SIZE (3))", (b"KL", b"KLMN"), (*PER, *OER)),
    ("OCTET STRING", "('4B'H | '4C'H)", (b"M",), ()),
    ("BIT STRING", "(SIZE (2..4))", (bits_of("1"), bits_of("11111")), (*PER, *OER, *JER)),
    ("BIT STRING", "(SIZE (2..MAX))", (bits_of(""), bits_of("1")), (*PER, *OER, *JER)),
    ("BIT STRING", "(SIZE (3))", (bits_of("11"), bits_of("1111")), (*PER, *OER, *JER)),
    # Between the sizes of a set: OER and JER see one range (X.696 8.2.8, X.697 7.2.8), PER from 2 to 5 too (11.9).
    ("BIT STRING", "(SIZE (2 | 5))", (bits_of("111"),), ()),
    ("BIT STRING { a(0), e(4) }", "(SIZE (2..4))", (bits_of("00001"),), (*PER, *OER, *JER)),
    ("IA5String", "(SIZE (2..4))", ("K", "KLMNO"), (*PER, *OER)),
    ("VisibleString", "(SIZE (2..4))", ("K", "KLMNO"), (*PER, *OER)),
    ("NumericString", "(SIZE (2..4))", ("1", "12345"), (*PER, *OER)),
    ("PrintableString", "(SIZE (3))", ("KL", "KLMN"), (*PER, *OER)),
    ("BMPString", "(SIZE (2..4))", ("K", "KLMNO"), (*PER, *OER)),
    ("UniversalString", "(SIZE (2..4))", ("K", "KLMNO"), (*PER, *OER)),
    ("UTF8String", "(SIZE (2..4))", ("K", "KLMNO"), ()),  # no known multiplier (X.691 30.6, X.696 8.2.2 h)
    ("IA5String", '(FROM ("K".."M"))', ("KNOB",), PER),
    ("UTF8String", '(FROM ("K".."M"))', ("KNOB",), ()),
    ("IA5String", '("KL" | "KM")', ("KN",), ()),
    ("SEQUENCE OF BOOLEAN", "(SIZE (2..4))", ([True], [True] * 5), PER),
    ("SET OF BOOLEAN", "(SIZE (3))", ([True], [True] * 5), PER),
    ("INTEGER", "(3..7)", (2, 8), (*PER, *OER)),
    ("INTEGER", "(3..MAX)", (2,), (*PER, *OER)),
    ("INTEGER", "(MIN..7)", (8,), OER),  # an unconstrained number with a sign under PER (X.691 13.2.4)
    ("INTEGER", "(3 | 7)", (5,), ()),
    ("BOOLEAN", "(TRUE)", (False,), ()),
    ("ENUMERATED { a, b, c }", "(a | b)", (2,), ()),
    # PER sends a REAL as X.690 11.3 spells it, whatever the constraint; BCIR holds it to the base and the numbers too.
    ("REAL", f"({_NUMBER % 2})", (Decimal("1.5"),), (*PER, *OER, *JER, *XER)),
    ("REAL", f"({_NUMBER % 10})", (1.5,), (*PER, *OER, *JER, *XER)),
    ("REAL", "(0 | PLUS-INFINITY)", (1.5, Decimal("1.5")), (*PER, *OER, *JER, *XER)),
    ("REAL", "(0..1)", (1.5, Decimal("1.5")), ()),
    ("OBJECT IDENTIFIER", "({1 2 3})", (Oid((1, 2, 4)),), ()),
    ("SEQUENCE { a INTEGER OPTIONAL }", "(WITH COMPONENTS { a PRESENT })", ({},), ()),
    ("CHOICE { a INTEGER, b BOOLEAN }", "(WITH COMPONENTS { a })", (("b", True),), ()),
)  # fmt: skip


def _pair(base: str, constraint: str) -> tuple:
    """`base`, and `base` under `constraint`, which on a list is written before the OF."""
    of = (
        f"{base.split(' OF ')[0]} {constraint} OF {base.split(' OF ')[1]}"
        if " OF " in base
        else f"{base} {constraint}"
    )
    text = f"T DEFINITIONS AUTOMATIC TAGS ::= BEGIN A ::= {base} B ::= {of} END"
    types = compile_module(text, "t").module.types
    return types["A"], types["B"]


def _written(kind, value, rule: str) -> bytes | None:
    try:
        return gser.encode_gser(kind, value) if rule == "gser" else tool.encode(kind, value, rule)
    except Asn1Error:
        return None


def _read(kind, octets: bytes, rule: str):
    return gser.decode_gser(octets, kind) if rule == "gser" else tool.decode(kind, octets, rule)


def _refused(kind, octets: bytes, rule: str) -> bool:
    try:
        _read(kind, octets, rule)
    except Asn1Error:
        return True
    return False


def test_a_rule_holds_a_value_to_what_it_sees_of_a_constraint_and_to_nothing_else():
    for base, constraint, values, sees in _SEEN:
        free, held = _pair(base, constraint)
        for value in values:
            row = (base, constraint, value)
            assert violations(held, value) and not violations(free, value), row
            for rule in _RULES:
                plain, said = _written(free, value, rule), _written(held, value, rule)
                assert plain is not None, (*row, rule)
                # Whether the constraint gives the type another form, and whether it says what a text in JSON or XML does
                # not: the base of a number. Else what is written without the constraint is the value itself.
                formed = rule in PER or constraint == "(SIZE (3))" or base == "INTEGER"
                based = rule in (*JER, *XER) and "base" in constraint
                if rule in sees:
                    assert said is None, (*row, rule, said)
                    assert formed or based or _refused(held, plain, rule), (*row, rule)
                else:
                    assert said is not None, (*row, rule)
                    assert _written(held, _read(held, said, rule), rule) == said, (*row, rule)
                    assert rule in (*PER, *OER) and formed or said == plain, (*row, rule)


#: Constraints to draw values around, on types that `_SEEN` has.
_AROUND = {
    "BIT STRING": (
        "(SIZE (2..4, ...))",
        "(SIZE (3), ...)",
        "(SIZE (0..1))",
        "(SIZE (3)) (SIZE (2..4, ...))",
    ),
    "BIT STRING { a(0), c(2), e(4) }": (
        "(SIZE (2 | 5))",
        "(SIZE (1..3 | 70..75, ..., 9))",
        "(SIZE (3))",
    ),
    "OCTET STRING": (
        "(SIZE (2..4, ...))",
        "(SIZE (2 | 5))",
        "(SIZE (0..1))",
        "(SIZE (3)) (SIZE (2..4, ...))",
    ),
    "IA5String": (
        '(FROM ("a".."f") ^ SIZE (1..3))',
        '(FROM ("a".."f") | SIZE (2))',
        '(FROM ("a"))',
        "(SIZE (2 | 5))",
    ),
    "BMPString": ("(SIZE (1..3 | 70..75, ..., 9))", "(SIZE (0..1))"),
    "INTEGER": (
        "(0..7, ...)",
        "(-5..70000)",
        "(0..7 | 100..300, ..., 9)",
        "(ALL EXCEPT 3)",
        "(0..255) (3, ...)",
    ),
    "REAL": (
        "(WITH COMPONENTS {..., base (2)})",
        "(WITH COMPONENTS {..., base (10)})",
        f"(0 | {_NUMBER % 2})",
        f"(0 | {_NUMBER % 10})",
    ),
    "SEQUENCE OF BOOLEAN": ("(SIZE (2 | 5))", "(SIZE (2..4, ...))"),
    "SET OF INTEGER": ("(SIZE (0..1))", "(SIZE (2..MAX))"),
}


def test_a_rule_reads_whatever_it_writes_and_writes_whatever_the_checker_admits():
    """Random values of each type without its constraint."""
    rng, refused, outside = random.Random(696), 0, 0
    pairs = [row[:2] for row in _SEEN]
    pairs += [
        (base, constraint) for base, constraints in _AROUND.items() for constraint in constraints
    ]
    for base, constraint in pairs:
        free, held = _pair(base, constraint)
        drawn = [random_value(free, rng, octets=None) for _ in range(40 if _THOROUGH else 4)]
        # A zero is of every REAL that has one, whatever base the numbers beside it have (X.680 21.5 NOTE 2).
        for value in drawn + [0.0] * (base == "REAL"):
            objections = violations(held, value)
            outside += bool(objections)
            for rule in _RULES:
                said, where = _written(held, value, rule), (base, constraint, rule, value)
                if said is None:
                    refused += 1
                    assert objections, where
                    continue
                again = _written(held, _read(held, said, rule), rule)
                assert again == said, (*where, said, again)
    assert outside > len(pairs) and refused > len(pairs), (outside, refused)
