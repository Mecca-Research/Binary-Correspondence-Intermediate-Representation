"""A REAL's constraints on every rail: what a component list, a range and set arithmetic hold.

X.680 21.5 NOTE 2 says what a list of a REAL's components leaves out: zero, minus zero, the two infinities and
NOT-A-NUMBER have no mantissa, so `WITH COMPONENTS { mantissa (..), base (2), exponent (..) }` holds none of them and a
type that has them names them beside it. X.696 12 then sends a REAL as IEEE 754 octets, or with a length, by what of
the constraint an encoding sees, and X.697 23.1 leaves `base10Value` out by a rule of its own.

Two predicates are held apart here. A codec holds a value to what its encoding sees (`constraints.real_seen`), as it
holds an INTEGER to its bounds; the constraint checker (`admit`) holds it to the whole constraint. The octets are
worked by hand from X.690 8.5 and 11.3 and from IEEE 754.
"""

from __future__ import annotations

import math
import random
from decimal import Decimal

from bcir.asn1.admit import same_value, violations
from bcir.asn1.codec import Strictness
from bcir.asn1.constraints import (
    RealComponents,
    SingleValue,
    ValueRange,
    ieee_width,
    real_bases,
    real_seen,
)
from bcir.asn1.generate import random_value
from bcir.asn1.jer import JerRules, decode_jer, encode_jer
from bcir.asn1.layout import layout
from bcir.asn1.oer import OerRules, decode_oer, encode_oer
from bcir.asn1.per import PerVariant, decode_per, encode_per
from bcir.asn1.schema import Primitive, resolve
from bcir.asn1.tags import Asn1Error, Universal
from bcir.asn1.tlv import decode_one, encode_tlv
from bcir.frontends.asn1 import compile_module
from bcir.frontends.asn1.lexer import Asn1SyntaxError
from bcir.frontends.asn1.lower import Asn1SemanticError

INF, NAN = math.inf, math.nan
REAL = Primitive(Universal.REAL, "REAL")
F32 = "WITH COMPONENTS { mantissa (-16777215..16777215), base (2), exponent (-149..104) }"
F64 = (
    "WITH COMPONENTS { mantissa (-9007199254740991..9007199254740991), base (2), "
    "exponent (-1074..971) }"
)
NAMED = "0 | -0 | PLUS-INFINITY | MINUS-INFINITY | NOT-A-NUMBER"


def _module(body: str) -> dict:
    return compile_module(f"M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n{body}\nEND", "x").module.types


def _type(constraint: str, beside: str = "", governor: str = "REAL"):
    return _module(f"T ::= {governor} {constraint}\n{beside}")["T"]


def _refused(call, *args, **options) -> str:
    try:
        got = call(*args, **options)
    except (Asn1Error, Asn1SemanticError, Asn1SyntaxError) as exc:
        return str(exc)
    raise AssertionError((args, options, got))


RULES = ("COER", "UPER", "APER", "DER")


def _written(kind, rule: str, value) -> str:
    """The octets of `value` under one rule."""
    if rule == "DER":
        return encode_tlv(kind.encode(value)).hex()
    if rule == "COER":
        return encode_oer(kind, value).hex()
    variant = PerVariant.ALIGNED if rule == "APER" else PerVariant.UNALIGNED
    return encode_per(kind, value, variant=variant).hex()


def _octets(kind, value) -> dict:
    return {rule: _written(kind, rule, value) for rule in RULES}


def _back(kind, rule: str, octets: str):
    data = bytes.fromhex(octets)
    if rule == "DER":
        return kind.decode(decode_one(data), strictness=Strictness.DER)
    if rule == "COER":
        return decode_oer(kind, data, rules=OerRules.CANONICAL)
    return decode_per(
        data, kind, variant=PerVariant.ALIGNED if rule == "APER" else PerVariant.UNALIGNED
    )


def test_an_ieee_form_is_chosen_by_what_an_encoding_sees():
    """X.696 12.1 to 12.4, and what of a constraint is visible (8.2)."""
    small = "WITH COMPONENTS { mantissa (-9..9), base (2), exponent (-3..3) }"
    for constraint, width in (
        # a zero beside the components: a mantissa that needs binary64, an exponent that neither
        # form has, and base 10
        ("(0 | WITH COMPONENTS { mantissa (-70000..70000), base (2), exponent (-30..30)})", 4),
        ("(0 | WITH COMPONENTS { mantissa (0..5000000000), base (2), exponent (-30..30)})", 8),
        ("(0 | WITH COMPONENTS { mantissa (0..65536), base (2), exponent (0..1500)})", None),
        ("(0 | WITH COMPONENTS { mantissa (-1234..1234), base (10), exponent (-5..5)})", None),
        ("", None),
        (f"({F32})", 4),
        (f"({F64})", 8),
        # a range of bases holds those of them that a REAL has, 2 and 10 (X.680 21.5): one that leaves 2 alone says it
        (f"({F32.replace('base (2)', 'base (2..<10)')})", 4),
        (f"({F32.replace('base (2)', 'base (2<..10)')})", None),
        (f"({F32.replace('base (2)', 'base (2..10)')})", None),
        # one past each bound of binary32, and of binary64
        (f"({F32.replace('-16777215..', '-16777216..')})", 8),
        (f"({F32.replace('..104', '..105')})", 8),
        (f"({F64.replace('..9007199254740991', '..9007199254740992')})", None),
        (f"({F64.replace('-1074..', '-1075..')})", None),
        # 12.1 d) and e): a union is the smallest range over its parts, and EXCEPT is ignored
        (f"({small} | {F64})", 8),
        ("(WITH COMPONENTS { mantissa (1), base (2), exponent (-1000) } | " + small + ")", 8),
        (f"({F64} ^ {small})", 4),
        (f"({F64}) ({F32})", 4),
        (f"({F32} EXCEPT 1.5)", 4),
        # not visible: a range, a value that is a number (8.2.2 l)), a union with one, a marker
        (f"({F32} | 0..1)", None),
        (f"({F32} | 1.5)", None),
        (f"({F32}, ...)", None),
        ("(WITH COMPONENTS { mantissa (-9..9, ...), base (2), exponent (-3..3) })", None),
        ("(0..1) (WITH COMPONENTS { base (2) })", None),
        (f"({F32}) (1..2)", 4),
        # the special values alone have no number, and so no form
        ("(0 | PLUS-INFINITY)", None),
    ):
        kind = _type(constraint)
        assert ieee_width(kind.constraint) == width, constraint
        report = layout(kind, "coer")
        if width:
            assert (report.min_bits, report.max_bits) == (8 * width, 8 * width), constraint
        else:
            assert report.max_bits is None or report.min_bits < report.max_bits, constraint


def test_a_type_has_the_special_values_it_names_and_each_rule_spells_them():
    """X.680 21.5 NOTE 2 and X.690 8.5.9: the octets of every special value where a type names it, and
    a refusal both ways where it does not."""
    ieee = {
        4: ("00000000", "80000000", "7f800000", "ff800000", "7fc00000"),
        8: tuple(top + "0" * 12 for top in ("0000", "8000", "7ff0", "fff0", "7ff8")),
    }
    specials = (
        ("0", 0.0, ""),
        ("-0", -0.0, "43"),
        ("PLUS-INFINITY", INF, "40"),
        ("MINUS-INFINITY", -INF, "41"),
        ("NOT-A-NUMBER", NAN, "42"),
    )
    for width, listed in ((4, F32), (8, F64)):
        every, none = _type(f"({NAMED} | {listed})"), _type(f"({listed})")
        for k, (name, value, octets) in enumerate(specials):
            general = f"{len(octets) // 2:02x}{octets}"
            want = {
                "COER": ieee[width][k],
                "UPER": general,
                "APER": general,
                "DER": "09" + general,
            }
            only = _type(f"({name} | {listed})")
            for kind in (every, only):
                assert _octets(kind, value) == want, (name, width)
                assert not violations(kind, value), (name, width)
                for rule, written in want.items():
                    assert same_value(REAL, _back(kind, rule, written), value), (rule, written)
            assert violations(none, value), name
            for rule, written in want.items():
                if rule == "DER":  # carries no constraint of any type: the checker holds it
                    continue
                assert "X.680 21.5 NOTE 2" in _refused(_written, none, rule, value), rule
                _refused(_back, none, rule, written)
        for value, octets in ((1.5, ("3fc00000", "3ff8" + "0" * 12)), (100.0, ("42c80000",
                              "4059" + "0" * 12)), (2.0**-149, ("00000001", "36a0" + "0" * 12))):  # fmt: skip
            assert _octets(none, value)["COER"] == octets[width == 8], (value, width)
        # of two sets, what both have
        for constraint in (f"((0 | PLUS-INFINITY | {listed}) ^ (0 | -0 | {listed}))",
                           f"(0 | PLUS-INFINITY | {listed}) (Other)"):  # fmt: skip
            both = _type(constraint, f"Other ::= REAL (0 | -0 | {listed})")
            for name, value, _octet in specials:
                for rule in RULES[:3]:
                    if name == "0":
                        _written(both, rule, value)
                    else:
                        _refused(_written, both, rule, value)


def test_canonical_oer_has_one_not_a_number():
    """IEEE 754 has many NaNs and X.696 names none: this rail writes the quiet one with no payload, reads
    only that one under CANONICAL-OER and any under BASIC-OER, where X.680 has the one value."""
    for listed, one, others in (
        (F32, "7fc00000", ("7fc00001", "ffc00000", "7f800001", "7fffffff")),
        (F64, "7ff8" + "0" * 12, ("7ff8" + "0" * 11 + "1", "fff8" + "0" * 12, "7ff0" + "0" * 11 + "1")),
    ):  # fmt: skip
        kind = _type(f"(NOT-A-NUMBER | {listed})")
        assert encode_oer(kind, NAN, rules=OerRules.BASIC).hex() == one
        for octets in (one, *others):
            assert math.isnan(decode_oer(kind, bytes.fromhex(octets), rules=OerRules.BASIC))
            if octets == one:
                assert math.isnan(_back(kind, "COER", octets))
            else:
                assert "NOT-A-NUMBER" in _refused(_back, kind, "COER", octets), octets
        without = _type(f"({listed})")
        for octets in (one, *others):
            for rules in OerRules:
                _refused(decode_oer, without, bytes.fromhex(octets), rules=rules)


def test_the_checker_holds_the_whole_constraint_and_a_codec_what_its_encoding_sees():
    two = (
        "(PLUS-INFINITY | WITH COMPONENTS { mantissa (1..100), base (2), exponent (-3..3) } | "
        "WITH COMPONENTS { mantissa (1000..2000), base (2), exponent (4) })"
    )
    kind = _type(two)
    seen = real_seen(kind.constraint)
    assert (seen.mantissa, seen.base, seen.exponent) == ((1, 2000), (2, 2), (-3, 4))
    assert seen.specials == {"inf"} and seen.numbers
    for value, inside, carried in (
        (100.0, True, True),  # 100 x 2^0
        (800.0, True, True),  # 100 x 2^3
        (16000.0, True, True),  # 1000 x 2^4
        (32000.0, True, True),  # 2000 x 2^4
        (INF, True, True),
        (101.0, False, True),  # 101 x 2^0 is in neither list, and within the range over both
        (900.0, False, True),  # 225 x 2^2
        (32016.0, False, False),  # 2001 x 2^4, and 4002 x 2^3: past the range over both
        (0.0625, False, False),  # 1 x 2^-4
        (-1.0, False, False),
        (0.0, False, False),
        (-INF, False, False),
    ):
        assert (not violations(kind, value)) == inside, value
        for encode in (encode_oer, encode_per):
            if carried:
                encode(kind, value)
            else:
                assert "is not a value of" in _refused(encode, kind, value), value
    # a component's own marker: this version's root and additions, and no bound for an encoding
    grown = _type("(WITH COMPONENTS { mantissa (1..9, ..., 20), base (2), exponent (0) })")
    assert real_seen(grown.constraint).mantissa == (None, None)
    for value, inside in ((9.0, True), (20.0, True), (16.0, False), (0.5, False)):
        assert (not violations(grown, value)) == inside, value
    assert encode_oer(grown, 16.0).hex() == "03800401"
    _refused(encode_oer, grown, 0.5)
    # an EXCEPT, which no encoding sees (X.696 8.2.6), of a component's values and of the REAL's
    for constraint in (
        "(WITH COMPONENTS { mantissa (1..9 EXCEPT 3), base (2), exponent (0) })",
        "(WITH COMPONENTS { mantissa (1..9), base (2), exponent (0) } EXCEPT {mantissa 3, base 2, exponent 0})",
    ):
        kind = _type(constraint)
        assert violations(kind, 3.0) and not violations(kind, 5.0), constraint
        assert encode_oer(kind, 3.0).hex() == "40400000", constraint


def test_a_range_of_reals_is_in_the_order_x680_gives_them():
    """X.680 51.4.2 NOTE: MINUS-INFINITY, the negative numbers, -0, 0, the positive numbers, PLUS-INFINITY
    and NOT-A-NUMBER, whatever a number's base; MIN and MAX are the ends of the parent type."""
    line = (-INF, Decimal("-1E300"), -2.5, Decimal("-0.1"), -5e-324, -0.0, 0.0, 5e-324, Decimal("0.1"),
            2.5, Decimal("2.5000001"), Decimal("1E300"), INF, NAN)  # fmt: skip
    for constraint, held in (
        ("(MIN..MAX)", line),
        ("(MIN<..<MAX)", line[1:-1]),
        ("(0..MAX)", line[6:]),
        ("(-0..MAX)", line[5:]),
        ("(MIN..-0)", line[:6]),
        ("(MIN<..<0)", line[1:6]),
        ("(-0.1..0.1)", line[3:9]),
        ("(-0.1<..<0.1)", line[4:8]),
        ("(2.5..PLUS-INFINITY)", line[9:13]),
        ("({mantissa 5, base 2, exponent -1}..2.5000001)", line[9:11]),
        ("(PLUS-INFINITY<..MAX)", line[13:]),
        ("(MIN..MAX EXCEPT 0..PLUS-INFINITY)", line[:6] + line[13:]),
        ("(-0.1 | 0.1)", (line[3], line[8])),
        ("(2.5)", ()),  # base 10, and the 2.5 above is base 2: another value (21.3)
        ("({mantissa 5, base 2, exponent -1})", (2.5,)),
        # MIN and MAX of a type that is itself constrained
        ("(-0.1..0.1) (MIN<..<MAX)", line[4:8]),
        ("(0 | WITH COMPONENTS {base (2)}) (0..MAX)", (0.0, 5e-324, 2.5)),
    ):
        kind = _type(constraint)
        for value in line:
            wanted = any(type(one) is type(value) and same_value(REAL, one, value) for one in held)
            assert (not violations(kind, value)) == wanted, (constraint, value)


def test_a_component_list_holds_a_number_when_one_of_its_spellings_meets_it():
    """X.680 21.3: a value is the number, whatever its spelling. Against every spelling there is."""
    rng = random.Random(51810)
    held = 0
    for _ in range(4000):
        base = rng.choice((2, 10))
        low, high = sorted(rng.randrange(-300, 300) for _ in range(2))
        least, most = sorted(rng.randrange(-6, 6) for _ in range(2))
        listed = RealComponents(
            (
                ("mantissa", ValueRange(low, high)),
                ("base", SingleValue(base)),
                ("exponent", ValueRange(least, most)),
            )
        )
        mantissa, exponent = rng.choice((-1, 1)) * rng.randrange(1, 400), rng.randrange(-7, 7)
        number = Decimal(mantissa) * Decimal(base) ** exponent
        value = float(number) if base == 2 else number.normalize()
        every = any(
            low <= m <= high and Decimal(m) * Decimal(base) ** e == number
            for e in range(least, most + 1)
            for m in (number / Decimal(base) ** e,)
            if m == m.to_integral_value()
        )
        assert listed.known(value) == every, (listed, value)
        other = Decimal(value) if base == 2 else float(value)
        assert not listed.known(other), (listed, other)  # the other base is another value
        for special in (0.0, -0.0, INF, -INF, NAN):  # 21.5 NOTE 2
            assert not listed.known(special), (listed, special)
        held += every
    assert 600 < held < 3400, held


def test_jer_leaves_the_base_out_where_a_visible_constraint_settles_it():
    """X.697 23.1.3 to 23.1.5 by the visibility of its 7.2: a base-10 number is a bare JSON number only
    where a non-extensible inner type constraint, alone or in set arithmetic whose other parts are visible,
    leaves the base 10; else it is `{"base10Value": ...}`, which says so."""
    ten, value = "WITH COMPONENTS { base (10) }", Decimal("1.5")
    bare = (
        f"({ten})",
        "(WITH COMPONENTS { ..., base (10) })",
        "(WITH COMPONENTS { mantissa (-99..99), base (2<..10), exponent (-9..9) })",
        f"(0 | -0 | PLUS-INFINITY | {ten})",
        f"({ten} EXCEPT 2.5)",  # 7.2.6
        f"(0..5 ^ {ten})",  # 7.2.4
        f"({ten}) (1..5)",
        f"({ten}) (1..5, ...)",  # 7.2.3: the last is not visible, and the first still is
        "(Ten)",  # 7.2.1 f)
    )
    named = (
        "",
        "(1.5)",  # 7.2.1 b): a single value that is a number is not visible
        f"(1.5 | {ten})",  # 7.2.5
        f"(0..5 | {ten})",
        f"({ten}, ...)",
        "(WITH COMPONENTS { base (10, ...) })",
        "(WITH COMPONENTS { base (2..10) })",
        "(WITH COMPONENTS { mantissa (-99..99) })",
        "(ALL EXCEPT WITH COMPONENTS { base (2) })",
        f"({ten} | WITH COMPONENTS {{ base (2) }})",
    )
    for constraints, text in ((bare, b"1.5"), (named, b'{"base10Value":1.5}')):
        for constraint in constraints:
            kind = _type(constraint, f"Ten ::= REAL ({ten})")
            for rules in JerRules:
                assert encode_jer(kind, value, rules=rules) == text, constraint
                assert same_value(REAL, decode_jer(text, kind, rules=rules), value), constraint
            other = b"1.5" if text != b"1.5" else b'{"base10Value":1.5}'
            if constraints is named:  # the bare number is a base-2 one there
                assert decode_jer(other, kind) == 1.5
            else:
                assert "23.4" in _refused(decode_jer, other, kind), constraint
                assert "is not base 10" in _refused(encode_jer, kind, 1.5), constraint
    # a zero beside a base-10 type leaves the bare number, and without a constraint base 10 is told
    price = "WITH COMPONENTS { mantissa (0..5000000), base (10), exponent (-6..6) }"
    assert encode_jer(_type(f"(0 | {price})"), Decimal("20.75")) == b"20.75"
    assert encode_jer(REAL, Decimal(83)) == b'{"base10Value":83}'
    assert encode_jer(REAL, 83.0) in (b"83", b"83.0")
    assert encode_jer(REAL, NAN) == b'"NaN"'


def test_a_dummy_in_a_reals_constraint_is_its_actual_parameter():
    """X.683: the text of a REAL's constraint may name a dummy anywhere, a component list's bounds
    included, and it is that dummy even where the module has a value of its name."""
    listed = "REAL (WITH COMPONENTS {mantissa (0..n), base (2), exponent (0..3)})"
    for body, actual, text in (
        ("{REAL : r} ::= REAL (0..r)", "1.5", "(0..{mantissa 15, base 10, exponent -1})"),
        ("{INTEGER : n} ::= " + listed, "5", "(0..5)"),
        ("{INTEGER : n} ::= " + listed + "\nn INTEGER ::= 9", "5", "(0..5)"),
        ("{INTEGER : mantissa} ::= REAL (WITH COMPONENTS {mantissa (-9..mantissa)})", "5", "(-9..5)"),
        ("{INTEGER : S} ::= REAL (WITH COMPONENTS {mantissa (S), base (2)})", "{0..7}", "(0..7)"),
        ("{INTEGER : n} ::= REAL ({mantissa n, base 2, exponent 0}..MAX)", "5",
         "({mantissa 5, base 2, exponent 0}..MAX)"),
        ("{INTEGER : m} ::= Q {m}\nQ {INTEGER : n} ::= " + listed, "6", "(0..6)"),
    ):  # fmt: skip
        kind = _type("", f"P {body}", f"P {{{actual}}}")
        written = kind.constraint
        if isinstance(written, RealComponents):
            written = written.of("mantissa")
        assert str(written) == text, (body, actual, kind.constraint)


def test_two_instances_are_one_only_where_the_text_of_their_actuals_means_one_thing():
    """X.683 9.7: an actual that holds a REAL's constraint, kept as its text until its type is known,
    is another type for another value of a dummy the text names. Read as its text alone, B below had
    A's bound. A dummy it does not name is no part of it, so a template that hands itself such an
    actual still comes back to an instance it is building. A value is one thing however it is written."""
    inner = "Q {T} ::= SEQUENCE {a T}\nA ::= P {1}\nB ::= P {2}\nC ::= P {1}\nD ::= P {one}\none %s ::= 1"
    for governor, held, text in (
        ("REAL", "REAL (0.5..n)", "({mantissa 5, base 10, exponent -1}..{mantissa %d, base 10, exponent 0})"),
        ("REAL", "REAL (n | 0.5)", "({mantissa %d, base 10, exponent 0} | {mantissa 5, base 10, exponent -1})"),
        ("INTEGER", "REAL (WITH COMPONENTS {mantissa (0..n)})", "(WITH COMPONENTS {mantissa (0..%d)})"),
    ):  # fmt: skip
        types = _module(f"P {{{governor} : n}} ::= Q {{{held}}}\n{inner % governor}")
        for name, bound in (("A", 1), ("B", 2), ("C", 1)):
            assert str(types[name].components[0].type.constraint) == text % bound, (name, held)
        assert types["C"] is types["A"] and types["D"] is types["A"], held
    types = _module(
        "T {REAL : n, X} ::= SEQUENCE {x X, u U {n} OPTIONAL}\n"
        "U {REAL : n} ::= SEQUENCE {t T {n, REAL (0.5..5)}, r REAL (0..n)}\nA ::= T {5, INTEGER}"
    )
    after = resolve(resolve(types["A"].components[1].type).components[0].type)
    assert str(after.components[0].type.constraint).startswith(
        "({mantissa 5, base 10, exponent -1}.."
    )
    assert resolve(resolve(after.components[1].type).components[0].type) is after


def test_the_bases_of_a_type_are_those_its_values_have():
    """X.680 21.8 reads a realnumber as base 2 where the type's numbers are all base 2."""
    for constraint, bases, default in (
        ("(WITH COMPONENTS { base (2) })", {2}, 1.5),
        ("(0 | PLUS-INFINITY | WITH COMPONENTS { base (2) })", {2}, 1.5),
        ("(WITH COMPONENTS { base (10) })", {10}, Decimal("1.5")),
        ("(WITH COMPONENTS { base (2) }, ...)", {2}, 1.5),
        ("(WITH COMPONENTS { base (2) }, ..., WITH COMPONENTS { base (10) })", {2, 10}, Decimal("1.5")),
        ("(WITH COMPONENTS { base (2) } | 1.5)", {2, 10}, Decimal("1.5")),
        ("(0..2)", {2, 10}, Decimal("1.5")),
        ("(ALL EXCEPT WITH COMPONENTS { base (10) })", {2, 10}, Decimal("1.5")),
    ):  # fmt: skip
        kind = _type(f"{{ v REAL {constraint} DEFAULT 1.5 }}", governor="SEQUENCE").components[0]
        assert real_bases(kind.type.constraint) == bases, constraint
        assert type(kind.default) is type(default) and kind.default == default, constraint


#: Types whose every value the generator can reach, for the two tests that draw from them.
_DRAWN = (
    f"({F32})",
    f"(0 | {F32})",
    f"({NAMED} | {F64})",
    "(-0 | WITH COMPONENTS { mantissa (-5..100), base (2), exponent (-3..3) })",
    f"((0 | {F32}) ^ (0 | PLUS-INFINITY))",
    "(WITH COMPONENTS { mantissa (1..9), base (10), exponent (-3..3) } | NOT-A-NUMBER)",
    "(-1.5<..{mantissa 3, base 2, exponent 1})",
    "(0..1 EXCEPT 0.5)",
)


def test_every_value_drawn_of_a_type_is_one_and_every_rule_carries_it():
    for constraint in _DRAWN:
        kind = _type(constraint)
        rng, distinct = random.Random(constraint), set()
        for _ in range(120):
            value = random_value(kind, rng)
            assert not violations(kind, value), (constraint, value)
            for rule, octets in _octets(kind, value).items():
                assert same_value(REAL, _back(kind, rule, octets), value), (constraint, rule, value)
            distinct.add(repr(value))
        assert len(distinct) > (20 if "^" not in constraint else 0), (constraint, len(distinct))


def test_the_generated_codec_holds_what_the_oracle_holds():
    """The generated C over the IEEE forms and their special values, DEFAULTs among them: the oracle's
    octets both ways, and its refusals."""
    from bcir.asn1.cgen import APER, COER, UPER
    from bcir.asn1.cgen_der import DER
    from bcir.tests.test_asn1_cgen import _schema_codec, _types

    text = (
        "M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n"
        f"F ::= REAL ({NAMED} | {F32})\nG ::= REAL ({NAMED} | {F64})\nZ ::= REAL (0 | {F32})\n"
        "S ::= SEQUENCE { a F DEFAULT NOT-A-NUMBER, b G DEFAULT PLUS-INFINITY, c F DEFAULT -0,"
        " d G DEFAULT MINUS-INFINITY, e Z DEFAULT 0, l SEQUENCE OF F }\nEND"
    )
    kind = _types(text)["S"]
    plain = {"a": NAN, "b": INF, "c": -0.0, "d": -INF, "e": 0.0, "l": [0.0, -0.0, INF, -INF, NAN]}
    values = [plain] + [{**plain, name: 1.5} for name in "abcde"]
    values += [{**plain, name: other} for name in "abcd" for other in (0.0, -0.0, INF, -INF, NAN)]
    values += [random_value(kind, seed) for seed in range(30)]
    outside = [{**plain, "e": other} for other in (-0.0, INF, -INF, NAN)]
    run = _schema_codec(text, "S", [COER, UPER, APER, DER], values + outside)
    if run is None:
        return
    rules = {"coer": "COER", "uper": "UPER", "aper": "APER", "der": "DER"}
    want = [_octets(kind, value) for value in values]
    got = run([f"enc {rule} {i}" for i in range(len(values)) for rule in rules])
    assert got == [f"OK {one[name]}" for one in want for name in rules.values()]
    got = run([f"dec {rule} 65536 {one[name]}" for one in want for rule, name in rules.items()])
    assert [line.split()[-1] for line in got] == [one[n] for one in want for n in rules.values()]
    got = run([f"enc {rule} {len(values) + i}" for i in range(len(outside)) for rule in rules])
    assert got == ["ERR 4"] * len(got), got
    # what the all-default value's octets are, by hand: a preamble of zeros and the five list items
    assert want[0]["COER"] == "00" + "0105" + "00000000800000007f800000ff8000007fc00000"
    assert want[0]["DER"] == "3010a50e" + "0900090143090140090141090142"
    again = "00" + "0101" + "7fc00001"  # another NaN is no CANONICAL-OER
    assert run([f"dec coer 65536 {again}"]) == ["ERR 3"]

    # each special value alone in a type: the others refused both ways, whichever they are
    names = (
        ("0", 0.0),
        ("-0", -0.0),
        ("PLUS-INFINITY", INF),
        ("MINUS-INFINITY", -INF),
        ("NOT-A-NUMBER", NAN),
    )
    for listed in (F32, F64):
        alone = "".join(f"{t} ::= REAL ({n} | {listed})\n" for t, (n, _) in zip("ABCDE", names))
        text = (
            f"M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n{alone}W ::= REAL ({NAMED} | {listed})\n"
            "S ::= CHOICE { a A, b B, c C, d D, e E }\nX ::= CHOICE { a W, b W, c W, d W, e W }\nEND"
        )
        narrow, every = _types(text)["S"], _types(text)["X"]
        cases = [(k, n, value) for k in range(5) for n, (_name, value) in enumerate(names)]
        run = _schema_codec(
            text, "S", [COER, UPER, APER, DER], [("abcde"[k], value) for k, _n, value in cases]
        )
        for i, (k, n, value) in enumerate(cases):
            chosen = ("abcde"[k], value)
            wide = _octets(every, chosen)
            own = _octets(narrow, chosen) if k == n else {}
            for rule, name in rules.items():
                got = run([f"enc {rule} {i}", f"dec {rule} 65536 {wide[name]}"])
                if k == n:
                    assert got[0] == f"OK {own[name]}" == f"OK {wide[name]}", (chosen, rule, got)
                    assert got[1].split()[-1] == wide[name], (chosen, rule, got)
                else:
                    assert got == ["ERR 4", "ERR 3"], (chosen, rule, got)


def _main() -> int:
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
