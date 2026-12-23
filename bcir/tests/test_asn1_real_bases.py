"""A REAL's base is part of its value, on every rail.

X.680 21.5 NOTE 1 counts a non-zero value represented in base 2 and one represented in base 10 as
two abstract values, and X.690 11.3 encodes each in its own way: 11.3.1 a binary encoding with an
odd mantissa, 11.3.2 the NR3 decimal form. So the value model holds a float for base 2 (and for
zero and the special values, which have no base) and a Decimal, exactly, for base 10. A base-10
value read as the nearest binary64 was written back in base 2, as another value.

The octets below are worked by hand from X.690 8.5 and 11.3 (02/2021).
"""

from __future__ import annotations

import math
import random
from decimal import Decimal

from bcir.asn1.admit import same_value, violations
from bcir.asn1.codec import Strictness
from bcir.asn1.gser import decode_gser, encode_gser
from bcir.asn1.jer import JerRules, decode_jer, encode_jer
from bcir.asn1.oer import decode_oer, encode_oer
from bcir.asn1.per import PerVariant, decode_per, encode_per
from bcir.asn1.schema import Primitive
from bcir.asn1.tags import Asn1Error, Universal
from bcir.asn1.tlv import decode_one, encode_tlv
from bcir.asn1.values import MAX_REAL_EXPONENT, base10_value
from bcir.asn1.xer import XerRules, decode_xer, encode_xer
from bcir.frontends.asn1 import compile_module
from bcir.frontends.asn1.lexer import Asn1SyntaxError
from bcir.frontends.asn1.lower import Asn1SemanticError

REAL = Primitive(Universal.REAL, "REAL")
HEAD = "M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n"

#: A value, its contents octets, and its text in JER, XER and GSER (None: it has none there).
_VALUES = (
    (1.5, "80ff03", "1.5", "1.5E0", "{ mantissa 3, base 2, exponent -1 }"),
    (10.0, "800105", "10.0", "1.0E1", "{ mantissa 5, base 2, exponent 1 }"),
    (-0.375, "c0fd03", "-0.375", "-3.75E-1", "{ mantissa -3, base 2, exponent -3 }"),
    (2.0**-128, "808001", "2.938735877055719e-39", "2.938735877055719E-39",
     "{ mantissa 1, base 2, exponent -128 }"),
    (5e-324, "81fbce01", "5e-324", "5.0E-324", "{ mantissa 1, base 2, exponent -1074 }"),
    (Decimal("1.5"), "0331352e452d31", '{"base10Value":1.5}', "1.5E0", "1.5E0"),
    (Decimal(10), "03312e4531", '{"base10Value":1E+1}', "1.0E1", "1E1"),
    (Decimal(1), "03312e452b30", '{"base10Value":1}', "1.0E0", "1E0"),
    (Decimal("-0.001"), "032d312e452d33", '{"base10Value":-0.001}', "-1.0E-3", "-1E-3"),
    (Decimal("3.14159"), "033331343135392e452d35", '{"base10Value":3.14159}', "3.14159E0",
     "3.14159E0"),
    (Decimal("7E-400"), "03372e452d343030", '{"base10Value":7E-400}', "7.0E-400", "7E-400"),
    (0.0, "", "0", "0", "0"),
    (-0.0, "43", '"-0"', "-0", None),
    (math.inf, "40", '"INF"', "<PLUS-INFINITY/>", "PLUS-INFINITY"),
    (-math.inf, "41", '"-INF"', "<MINUS-INFINITY/>", "MINUS-INFINITY"),
    (math.nan, "42", '"NaN"', "<NOT-A-NUMBER/>", None),
)  # fmt: skip


def _refused(call, *args, **options) -> str:
    try:
        got = call(*args, **options)
    except (Asn1Error, Asn1SemanticError, Asn1SyntaxError) as exc:
        return str(exc)
    raise AssertionError((args, options, got))


def _ber(contents: bytes, strictness=Strictness.BER):
    return REAL.decode(decode_one(bytes([9, len(contents)]) + contents), strictness=strictness)


def _same(left, right) -> bool:
    return type(left) is type(right) and same_value(REAL, left, right)


def test_each_base_has_its_own_octets_and_its_own_text():
    seen = set()
    for value, contents, jer, xer, gser in _VALUES:
        octets = bytes.fromhex(contents)
        counted = bytes([len(octets)]) + octets
        assert encode_tlv(REAL.encode(value)) == b"\x09" + counted, value
        assert _same(_ber(octets, Strictness.DER), value)
        for variant in PerVariant:
            assert encode_per(REAL, value, variant=variant) == counted
            assert _same(decode_per(counted, REAL, variant=variant), value)
        assert encode_oer(REAL, value) == counted and _same(decode_oer(REAL, counted), value)
        for rules in JerRules:
            assert encode_jer(REAL, value, rules=rules).decode() == jer
            assert _same(decode_jer(jer.encode(), REAL, rules=rules), value)
        # XER writes the two bases alike, and a REAL of either base is read as the number it is,
        # in base 10: the notation of a realnumber (X.680 21.6). A base-2 value is not lost where
        # its type says base 2 (`test_the_notation_says_which_base`).
        element = f"<REAL>{xer}</REAL>".encode()
        for rules in XerRules:
            assert encode_xer(REAL, value, rules=rules) == element
            read = decode_xer(element, REAL, rules=rules)
            finite = isinstance(value, Decimal) or (math.isfinite(value) and value)
            assert _same(read, base10_value(xer) if finite else value), (value, read)
        if gser is None:
            assert "RFC 3641 gives REAL no form" in _refused(encode_gser, REAL, value)
        else:
            assert encode_gser(REAL, value) == gser.encode()
            assert _same(decode_gser(gser.encode(), REAL), value)
        seen.add(contents)
    assert len(seen) == len(_VALUES)


def test_a_value_of_the_other_base_is_another_value():
    kind = compile_module(
        HEAD + "T ::= SEQUENCE { a REAL DEFAULT 1.5, b REAL DEFAULT { mantissa 3, base 2, "
        "exponent -1 }, c REAL DEFAULT 0 }\nEND",
        "x",
    ).module.types["T"]
    two, ten = 1.5, Decimal("1.5")
    assert not same_value(REAL, two, ten) and same_value(REAL, ten, Decimal("1.50"))
    assert same_value(REAL, math.nan, math.nan) and not same_value(REAL, 0.0, -0.0)
    defaults = {"a": ten, "b": two, "c": 0.0}
    for value, der, uper in (
        (defaults, "3000", "00"),
        ({"a": Decimal("0.15E1"), "b": two, "c": 0.0}, "3000", "00"),
        ({"a": two, "b": two, "c": 0.0}, "3005800380ff03", "8070 1fe0 60"),
        ({"a": ten, "b": ten, "c": 0.0}, "300981070331352e452d31", "40e0 6626 a5c8 a5a6 20"),
        ({"a": ten, "b": two, "c": -0.0}, "3003820143", "2028 60"),
    ):
        got = encode_tlv(kind.encode(value))
        assert got.hex() == der, (value, got.hex())
        assert same_value(kind, kind.decode(decode_one(got), strictness=Strictness.DER), value)
        got = encode_per(kind, value)
        assert got.hex() == uper.replace(" ", ""), (value, got.hex())
        assert same_value(kind, decode_per(got, kind), value)


def test_ber_reads_every_form_of_a_value_and_der_one():
    """X.690 8.5.6 to 8.5.8: base 8 and base 16 are a sender's options for a base-2 value, and so are
    ISO 6093's NR1, NR2 and NR3 for a base-10 one."""
    forms = (
        ("80ff03", 1.5),
        ("8001ff", 510.0),  # an odd mantissa, whatever its length
        ("80fe06", 1.5),  # an even mantissa
        ("84ff03", 3.0),  # the scale factor F
        ("9001 01", 8.0),  # base 8
        ("a001 01", 16.0),  # base 16
        ("81ffff 03", 1.5),  # two octets of an exponent one holds
        ("8301ff 03", 1.5),  # and a counted exponent
        (b"\x01  15".hex(), Decimal(15)),
        (b"\x01+0150".hex(), Decimal(150)),
        (b"\x021.50".hex(), Decimal("1.5")),
        (b"\x02-,5".hex(), Decimal("-0.5")),
        (b"\x031.5E+0".hex(), Decimal("1.5")),
        (b"\x03150.E-2".hex(), Decimal("1.5")),
        (b"\x0315.E-1".hex(), Decimal("1.5")),
        (b"\x010".hex(), 0.0),
    )
    canonical = set()
    for contents, value in forms:
        octets = bytes.fromhex(contents)
        assert _same(_ber(octets), value), (contents, _ber(octets))
        written = encode_tlv(REAL.encode(value))[2:]
        if octets == written:
            canonical.add(contents)
        else:
            assert "11.3" in _refused(_ber, octets, Strictness.DER), contents
    assert canonical == {"80ff03", b"\x0315.E-1".hex()} | {"8001ff"} & canonical
    for contents in (b"\x011.5", b"\x021E1", b"\x0315", b"\x03", b"\x0115 ", b"\x041", b"\x03E1"):
        assert "8.5" in _refused(_ber, contents), contents


def test_the_notation_says_which_base():
    """X.680 21.8: a `realnumber` is a base-10 value, unless the type admits base 2 alone, and a
    SequenceValue names its base (21.6). A component list holds no zero and no special value, which
    the type names beside it (21.5 NOTE 2)."""
    binary = (
        "REAL (0 | PLUS-INFINITY | MINUS-INFINITY | NOT-A-NUMBER | "
        "WITH COMPONENTS { mantissa (-16777215..16777215), base (2), exponent (-149..104) })"
    )
    for text, value in (
        ("5", Decimal(5)),
        ("0", 0.0),
        ("0.", 0.0),
        ("1.5", Decimal("1.5")),
        ("-1.5E3", Decimal(-1500)),
        ("1.5e-3", Decimal("0.0015")),
        ("{ mantissa 1, base 2, exponent 3 }", 8.0),
        ("{ mantissa 314159, base 10, exponent -5 }", Decimal("3.14159")),
        ("{ mantissa -1, base 10, exponent 0 }", Decimal(-1)),
        ("PLUS-INFINITY", math.inf),
        ("MINUS-INFINITY", -math.inf),
        ("NOT-A-NUMBER", math.nan),
    ):
        types = compile_module(
            HEAD + f"T ::= SEQUENCE {{ v REAL DEFAULT {text}, w {binary} DEFAULT "
            f"{text if 'base 10' not in text else '1.5'} }}\nEND",
            "x",
        ).module.types
        v, w = (component.default for component in types["T"].components)
        assert _same(v, value), (text, v)
        assert isinstance(w, float) and ("base 10" in text or _same(w, float(value))), (text, w)
    for text, why in (
        ("1.50E+3", "unexpected character '+'"),
        ("0.0", "starts with a zero that no fractional part with a digit above 0 follows"),
        ("{ mantissa 0, base 2, exponent 1 }", "a mantissa that is not 0"),
        ("{ mantissa 1, base 3, exponent 1 }", "base 2 or 10"),
        ("{ base 2, mantissa 1, exponent 1 }", "{mantissa M, base B, exponent E}"),
        ('"1.5"', "REAL"),
        ("{ mantissa 1, base 2, exponent 5000 }", "binary64"),
        ("1E100000000000000001", "past the range"),
    ):
        said = _refused(
            compile_module, HEAD + f"T ::= SEQUENCE {{ v REAL DEFAULT {text} }}\nEND", "x"
        )
        assert why in said, (text, said)
    # A text rule reads a number of the binary type as the base-2 value it admits alone.
    kind = compile_module(HEAD + f"T ::= {binary}\nEND", "x").module.types["T"]
    for rules in XerRules:
        element = encode_xer(kind, 0.1000000014901161193847656250, name="T", rules=rules)
        assert _same(decode_xer(element, kind, name="T", rules=rules), 0.10000000149011612)
    assert violations(kind, Decimal("1.5")) and not violations(kind, 1.5)
    assert not violations(REAL, Decimal("1.5"))


def test_a_base_ten_exponent_has_a_bound_and_every_rail_the_same():
    edge = MAX_REAL_EXPONENT
    for text in (f"1E{edge}", f"-7E-{edge}", f"1.5E{edge + 1}", f"10E{edge - 1}"):
        value = base10_value(text)
        for encode, decode in (
            (lambda v: encode_tlv(REAL.encode(v))[2:], lambda d: _ber(d, Strictness.DER)),
            (lambda v: encode_per(REAL, v), lambda d: decode_per(d, REAL)),
            (lambda v: encode_oer(REAL, v), lambda d: decode_oer(REAL, d)),
            (lambda v: encode_jer(REAL, v), lambda d: decode_jer(d, REAL)),
            (lambda v: encode_xer(REAL, v), lambda d: decode_xer(d, REAL)),
            (lambda v: encode_gser(REAL, v), lambda d: decode_gser(d, REAL)),
        ):
            assert _same(decode(encode(value)), value), text
    for text in (f"1E{edge + 1}", f"-7E-{edge + 1}", f"10E{edge}", "1E" + "9" * 4000):
        past = "past the range this model holds"
        assert past in _refused(base10_value, text)
        if len(text) < 100:
            assert past in _refused(_ber, b"\x03" + text.replace("E", ".E").encode())
        assert past in _refused(decode_jer, f'{{"base10Value":{text}}}'.encode(), REAL)
        assert past in _refused(decode_xer, f"<REAL>{text}</REAL>".encode(), REAL)
        assert past in _refused(decode_gser, text.encode(), REAL)
    # A zero has no base, and so no exponent that matters.
    assert base10_value("0E" + "9" * 50) == 0.0 and math.copysign(1.0, base10_value("-0.0E5")) < 0


def test_what_is_no_real_is_refused_by_every_encoder():
    """An int among them, which JER and XER took for a base-2 value: it does not say its base."""
    none = (Decimal(0), Decimal("-0"), Decimal("Infinity"), Decimal("NaN"), Decimal("sNaN"))
    for value in (*none, 5, 0, True, "1", None):
        assert violations(REAL, value), value
        for encode in (encode_per, encode_oer, encode_jer, encode_xer, encode_gser):
            assert "is a float, base 2" in _refused(encode, REAL, value), (encode.__name__, value)
        said = _refused(REAL.encode, value)
        assert ("is a float, base 2" if isinstance(value, Decimal) else "mapped to") in said or (
            "not REAL" in said
        ), said


def test_random_base_ten_values_come_back_exactly_on_every_rail():
    rng = random.Random(6812021)
    for _ in range(400):
        digits = rng.randrange(1, 10 ** rng.randrange(1, 60))
        value = base10_value(f"{'-' * rng.randrange(2)}{digits}E{rng.randrange(-9999, 9999)}")
        assert _same(_ber(encode_tlv(REAL.encode(value))[2:], Strictness.DER), value)
        for variant in PerVariant:
            assert _same(
                decode_per(encode_per(REAL, value, variant=variant), REAL, variant=variant), value
            )
        assert _same(decode_oer(REAL, encode_oer(REAL, value)), value)
        for rules in JerRules:
            assert _same(decode_jer(encode_jer(REAL, value, rules=rules), REAL, rules=rules), value)
        for rules in XerRules:
            assert _same(decode_xer(encode_xer(REAL, value, rules=rules), REAL, rules=rules), value)
        assert _same(decode_gser(encode_gser(REAL, value), REAL), value)


def _main() -> int:
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
