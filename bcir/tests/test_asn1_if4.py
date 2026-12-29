"""IF-4a: the oracle's own PER and OER for the constructs IF-3's census found them refusing.

IF-4 lands cgen's constructs against the oracle's octets, so the oracle carries them first
(docs/BCIR_INTERFACE_PHASE_ROADMAP.md, IF-4):

  * X.691 §16 and X.696 §13, BIT STRING: the bits and never a padding bit; PER's fixed sizes
    unaligned to 16 bits and aligned below 64K, a length that counts BITS otherwise;
  * X.691 §15 and X.696 §12, REAL: CER's contents octets after a length, X.690 §11.3's one
    spelling on every rule;
  * X.691 §25, RELATIVE-OID: its arcs, unpacked, after a length (OER already had it);
  * UTCTime and GeneralizedTime, which X.680 §47.1 and §46.1 define as VisibleString: PER's
    known-multiplier form and OER's length and octets, held to DER's spelling (X.690 §11.7,
    §11.8) on the canonical rules.

Each vector below was checked against asn1tools 0.167.0 (MIT), an out-of-tree comparator,
where it agrees with the standard; where it does not, the line says why (an empty outermost
encoding is X.691 §11.1's one zero octet, asn1tools writes none; it writes REAL -0.0 as +0 and
a mantissa with a leading zero octet; its OER time is not DER's spelling).

What building them found, on rails that already shipped, each held here:

  * the DER rail read `80 FF 02` as a REAL -- 1.0 with an even mantissa, which X.690 §11.3.1
    spells `80 00 01` -- because `codec.from_tlv` never passed `der` to `decode_real`;
  * `encode_real` gave an exponent of -2^(8k) one octet too many (`FF 80` for 2^-128), which
    the DER decoder then refused: the encoder could not round-trip 2^-128 through DER;
  * `decode_real` raised OverflowError on a BER exponent past 2^1024 (a traceback on a peer's
    input) and rounded one below 2^-1074 to a signed zero the encoder spells otherwise;
  * every PER decoder of an extensible SIZE or INTEGER read the extension bit set over a value
    inside the root -- a second spelling of every root value (cgen's C already refused it for
    INTEGER) -- and §11.9's length range, which forgets an upper bound at or past 64K, wrote
    80000 octets of `SIZE (0..70000, ...)` with the bit clear and read 80000 octets as a
    `SIZE (0..70000)` value. One predicate, `per._size_verdict`, holds every site now.

`tools/testing/faults/if4.json` breaks each fix and each construct's layout.
"""

from __future__ import annotations

import functools
import os

from bcir.asn1 import oer, per
from bcir.asn1.codec import NULL, Asn1Error, RelativeOid, Strictness, from_tlv
from bcir.asn1.generate import random_value
from bcir.asn1.tlv import decode_one
from bcir.asn1.values import BitString, decode_real, encode_real
from bcir.frontends.asn1 import Asn1SemanticError, compile_module

U, A = per.PerVariant.UNALIGNED, per.PerVariant.ALIGNED
COER, BOER = oer.OerRules.CANONICAL, oer.OerRules.BASIC

_SRC = """IF4 DEFINITIONS AUTOMATIC TAGS ::= BEGIN
S4 ::= SEQUENCE { f BOOLEAN, b BIT STRING (SIZE (4)) }
S20 ::= SEQUENCE { f BOOLEAN, b BIT STRING (SIZE (20)) }
SV ::= SEQUENCE { f BOOLEAN, b BIT STRING (SIZE (0..8)) }
SU ::= SEQUENCE { f BOOLEAN, b BIT STRING }
B4 ::= BIT STRING (SIZE (4))
B12 ::= BIT STRING (SIZE (12))
B ::= BIT STRING
R ::= REAL
O ::= RELATIVE-OID
UT ::= UTCTime
GT ::= GeneralizedTime
ST ::= SEQUENCE { f BOOLEAN, u UTCTime }
I ::= INTEGER (0..7, ...)
OS ::= OCTET STRING (SIZE (1..3, ...))
VS ::= VisibleString (SIZE (2..4, ...))
BX ::= BIT STRING (SIZE (0..8, ...))
L ::= SEQUENCE (SIZE (1..2, ...)) OF BOOLEAN
Wide ::= OCTET STRING (SIZE (0..70000, ...))
WideFixed ::= OCTET STRING (SIZE (0..70000))
Iu ::= INTEGER
OSu ::= OCTET STRING
VSu ::= VisibleString
BXu ::= BIT STRING
Lu ::= SEQUENCE OF BOOLEAN
All ::= SEQUENCE { a BIT STRING OPTIONAL, r REAL, o RELATIVE-OID, u UTCTime, g GeneralizedTime,
  x BIT STRING (SIZE (3..30, ...)) }
END
"""


@functools.lru_cache(maxsize=1)
def _types() -> dict:
    return compile_module(_SRC, "if4.asn1").module.types


def _refused(fn, what: str) -> str:
    try:
        result = fn()
    except (Asn1Error, Asn1SemanticError) as exc:
        return str(exc)
    raise AssertionError(f"{what}: accepted, returning {result!r}")


def _rules(kind):
    """(name, encode, decode) for the four rules, each decoding what it encodes."""
    return (
        ("UPER", lambda v: per.encode_per(kind, v), lambda b: per.decode_per(b, kind)),
        (
            "APER",
            lambda v: per.encode_per(kind, v, variant=A),
            lambda b: per.decode_per(b, kind, variant=A),
        ),
        (
            "COER",
            lambda v: oer.encode_oer(kind, v, rules=COER),
            lambda b: oer.decode_oer(kind, b, rules=COER),
        ),
        (
            "BOER",
            lambda v: oer.encode_oer(kind, v, rules=BOER),
            lambda b: oer.decode_oer(kind, b, rules=BOER),
        ),
    )


#: (type, value, UPER, APER, COER), each read back to the value on its own rule.
_VECTORS = (
    # X.691 §16.9: four bits after the BOOLEAN, unaligned in both variants
    ("S4", {"f": True, "b": BitString(b"\xb0", 4)}, "d8", "d8", "ffb0"),
    # §16.10: twenty bits, octet-aligned in ALIGNED
    ("S20", {"f": True, "b": BitString(b"\x12\x34\x50", 4)}, "891a28", "80123450", "ff123450"),
    # §16.11: a constrained length (4 bits for 0..8), the bits aligned in ALIGNED
    ("SV", {"f": True, "b": BitString(b"\xa8", 3)}, "ad40", "a8a8", "ff0203a8"),
    # §16.11: an unconstrained length counting BITS
    ("SU", {"f": True, "b": BitString(b"\xa0", 5)}, "81d0", "8003a0", "ff0205a0"),
    # X.696 §13.2: a fixed size is the bits padded to an octet, no length, no unused-bit octet
    ("B12", BitString(b"\xab\xc0", 4), "abc0", "abc0", "abc0"),
    # X.696 §13.3: a length, the unused-bit count, the bits
    ("B", BitString(b"\xa0", 5), "03a0", "03a0", "0205a0"),
    # X.691 §15, X.696 §12: 1.5 is CER's 80 FF 03 after its length
    ("R", 1.5, "0380ff03", "0380ff03", "0380ff03"),
    # -0.0 is X.690 §8.5.9's special value 43 (asn1tools writes +0)
    ("R", -0.0, "0143", "0143", "0143"),
    # X.691 §25: 1 and 200 each their own subidentifier, unpacked
    ("O", RelativeOid((1, 200)), "03018148", "03018148", "03018148"),
    # a VisibleString: 7 bits a character in UNALIGNED, 8 in ALIGNED, the octets in OER
    (
        "UT",
        "991231235959Z",
        "0d72e58b266c59336ae5ab9b40",
        "0d3939313233313233353935395a",
        "0d3939313233313233353935395a",
    ),
    (
        "GT",
        "20240229120000.5Z",
        "1164c193460c993962c983060c1735b4",
        "1132303234303232393132303030302e355a",
        "1132303234303232393132303030302e355a",  # asn1tools: `0e...` without the Z
    ),
    (
        "ST",
        {"f": True, "u": "991231235959Z"},
        "86b972c593362c99b572d5cda0",
        "800d3939313233313233353935395a",
        "ff0d3939313233313233353935395a",
    ),
)


def test_per_and_oer_write_bit_strings_reals_relative_oids_and_times_as_the_standards_lay_them_out():
    types = _types()
    for name, value, uper, aper, coer in _VECTORS:
        rules = {rule: (encode, decode) for rule, encode, decode in _rules(types[name])}
        for rule, want in (("UPER", uper), ("APER", aper), ("COER", coer)):
            encode, decode = rules[rule]
            got = encode(value).hex()
            assert got == want, (name, rule, value, got, want)
            back = decode(bytes.fromhex(want))
            assert repr(back) == repr(value), (name, rule, back, value)


def test_generated_values_round_trip_on_every_rule():
    """IF-3's generator over every construct of this slice at once, through all four rules."""
    kind = _types()["All"]
    for seed in range(60):
        value = random_value(kind, seed)
        for rule, encode, decode in _rules(kind):
            back = decode(encode(value))
            assert repr(back) == repr(value), (rule, seed, value, back)


def test_the_canonical_rules_hold_a_time_to_ders_spelling_and_the_basic_rules_to_x680s():
    """`9912312359Z` is a UTCTime X.680 §47.3 admits (no seconds), and one DER does not. The canonical
    rules write the instant with its seconds and read no other text of it, and so does an encoder of
    BASIC-PER: X.691 §10.6.5 holds both of its rule sets to X.690 §11.8, where X.696 §31.11 so holds
    CANONICAL-OER alone. The basic rules read the text as it is."""
    from bcir.asn1.schema import Primitive
    from bcir.asn1.tags import Universal

    kind = _types()["UT"]
    loose, settled = "9912312359Z", "991231235900Z"
    for rules in (per.PerRules.CANONICAL, per.PerRules.BASIC):
        assert per.encode_per(kind, loose, rules=rules) == per.encode_per(
            kind, settled, rules=rules
        )
    assert oer.encode_oer(kind, loose, rules=COER) == oer.encode_oer(kind, settled, rules=COER)
    # §10.6.5 encodes a time as the VisibleString that X.680 §47.1 defines it to be
    basic_per = per.encode_per(Primitive(Universal.VISIBLE_STRING, "VisibleString"), loose)
    basic_oer = oer.encode_oer(kind, loose, rules=BOER)
    assert per.decode_per(basic_per, kind, rules=per.PerRules.BASIC) == loose
    assert oer.decode_oer(kind, basic_oer, rules=BOER) == loose
    assert "11.8" in _refused(lambda: per.decode_per(basic_per, kind), "CANONICAL-PER reading it")
    assert "11.8" in _refused(
        lambda: oer.decode_oer(kind, basic_oer, rules=COER), "CANONICAL-OER reading it"
    )
    # and a text X.680 does not admit at all is refused by both
    for rules in (per.PerRules.BASIC, per.PerRules.CANONICAL):
        _refused(lambda r=rules: per.encode_per(kind, "yesterday", rules=r), "not a time")


def test_a_real_has_one_spelling_on_every_rule():
    """`80 FF 02` is 1.0 with an even mantissa, a second spelling X.690 §11.3.1 rules out; X.691
    §15 and X.696 §12 send CER's contents octets on every rule, the basic ones included."""
    second = bytes.fromhex("80ff02")
    assert "11.3.1" in _refused(
        lambda: from_tlv(decode_one(b"\x09\x03" + second), strictness=Strictness.DER),
        "DER reading 80 FF 02",
    )
    assert from_tlv(decode_one(b"\x09\x03" + second), strictness=Strictness.BER) == 1.0
    kind = _types()["R"]
    for rule, _encode, decode in _rules(kind):
        assert "11.3.1" in _refused(lambda d=decode: d(b"\x03" + second), f"{rule} reading it")
    # The exponent in the fewest octets: 2^-128's is 80, not FF 80 (which DER refuses).
    for value in (2.0**-128, -(2.0**-128), 2.0**-1000, 2.0**127):
        octets = encode_real(value)
        assert decode_real(octets, der=True) == value, (value, octets.hex())
    assert encode_real(2.0**-128).hex() == "808001"


_IEEE_MODULE = """T DEFINITIONS AUTOMATIC TAGS ::= BEGIN
F ::= REAL (0 | WITH COMPONENTS { mantissa (-16777215..16777215), base (2), exponent (-149..104) })
D ::= REAL (0 | WITH COMPONENTS { mantissa (-9007199254740991..9007199254740991), base (2), exponent (-1074..971) })
N ::= REAL (0 | WITH COMPONENTS { mantissa (0..100), base (2), exponent (-3..3) })
U ::= REAL
I ::= U (0 | WITH COMPONENTS { mantissa (-16777215..16777215), base (2), exponent (-149..104) })
B ::= REAL (WITH COMPONENTS { mantissa (-16777215..16777215), base (10), exponent (-149..104) })
W ::= REAL (WITH COMPONENTS { base (2) })
END"""


def test_a_real_within_ieee_bounds_is_sent_as_its_ieee_754_octets_under_oer():
    """X.696 12.2 and 12.3: a REAL whose WITH COMPONENTS constraint holds base to 2 and its
    mantissa and exponent within binary32's (or binary64's) bounds is four (eight) octets of IEEE
    754 in network order, as asn1c sends it. The parser used to consume every inner subtype
    constraint unmodelled, and so sent such a value as a length and X.690 contents. Through a
    reference too; not with base 10, whose values are no IEEE form's; and on an INTEGER, which has
    no components, it is no constraint at all (X.680 51.8.5)."""
    from bcir.asn1.constraints import (
        RealComponents,
        SingleValue,
        Union,
        ValueRange,
        ieee_width,
    )

    types = compile_module(_IEEE_MODULE, "ieee.asn1").module.types
    assert [ieee_width(getattr(types[n], "constraint", None)) for n in "FDNUIB"] == [
        4, 8, 4, None, 4, None
    ]  # fmt: skip
    assert isinstance(types["F"].constraint, Union)
    assert isinstance(types["F"].constraint.parts[1], RealComponents)
    on_an_integer = _IEEE_MODULE.replace("W ::= REAL", "W ::= INTEGER")
    assert "51.8.5" in _refused(
        lambda: compile_module(on_an_integer, "q.asn1"), "an INTEGER's base"
    )
    for value, f32 in ((0.5, "3f000000"), (-1.5, "bfc00000"), (2.0**-149, "00000001")):
        assert oer.encode_oer(types["F"], value).hex() == f32
        assert oer.decode_oer(types["F"], bytes.fromhex(f32)) == value
    assert oer.encode_oer(types["D"], 0.1).hex() == "3fb999999999999a"
    assert oer.encode_oer(types["U"], 0.5).hex() == "0380ff01"  # 12.1: unconstrained
    # the admission predicate: some spelling M x 2^E within both bounds, and no zero or special value
    # (X.680 21.5 NOTE 2)
    listed = RealComponents(
        (
            ("mantissa", ValueRange(0, 100)),
            ("base", SingleValue(2)),
            ("exponent", ValueRange(-3, 3)),
        )
    )
    assert listed.known(800.0)  # 100 x 2^3
    assert not listed.known(0.0625)  # 1 x 2^-4: no E within -3..3
    assert not listed.known(1024.0)  # 1 x 2^10 is 128 x 2^3: M past 100
    assert not listed.known(101.0) and not listed.known(-1.0)
    for special in (float("inf"), float("-inf"), float("nan"), -0.0, 0.0):
        assert not listed.known(special), special


def test_a_real_within_ieee_bounds_holds_its_value_set_on_every_rule():
    """Every rule refuses a value outside a REAL's WITH COMPONENTS bounds both ways: an encoder
    the value, a decoder the octets -- an IEEE infinity, NaN or minus zero under OER, which the
    type does not name beside its component list (X.680 21.5 NOTE 2), a
    binary64 value sent to a binary32 type under PER, and under PER and OER's general form any
    spelling but the binary one, since X.690 11.3.1 spells a base-2 value in it alone. The
    checker admits what the bounds admit, and the generator draws only such values."""
    from bcir.asn1.admit import violations

    types = compile_module(_IEEE_MODULE, "ieee.asn1").module.types
    f, d, n = types["F"], types["D"], types["N"]
    for kind, value in ((f, 0.1), (f, float("inf")), (f, -0.0), (n, 101.0), (d, float("nan"))):
        for rule, encode, _decode in _rules(kind):
            _refused(lambda e=encode, v=value: e(v), f"{rule} writing {value!r}")
    for octets in ("7f800000", "ff800000", "7fc00000", "80000000"):
        _refused(lambda o=octets: oer.decode_oer(f, bytes.fromhex(o)), f"COER reading {octets}")
    past = per.encode_per(d, 0.1)
    _refused(lambda: per.decode_per(past, f), "UPER reading binary64's 0.1 as binary32")
    decimal = bytes.fromhex("06" + "03352e452d31")  # NR3's 5.E-1, a base-10 0.5
    for rule, _encode, decode in _rules(f):
        if rule.endswith("OER"):
            continue
        assert "11.3.1" in _refused(lambda dec=decode: dec(decimal), f"{rule} reading 5.E-1")
    w = types["W"]  # base 2 and nothing else: no IEEE form, so OER's general one (12.1)
    assert "11.3.1" in _refused(lambda: oer.decode_oer(w, decimal), "COER reading 5.E-1 as W")
    assert oer.decode_oer(w, bytes.fromhex("0380ff01")) == 0.5
    assert per.decode_per(decimal, types["U"]) == 0.5  # unconstrained: any canonical spelling
    # 8.5.7.4 d): a counted exponent's first nine bits are not all zeros or all ones, under BER too
    padded = b"\x09\x05\x83\x02\x00\x7f\x01"  # +127 in two octets: nine zeros
    assert "8.5.7.4" in _refused(
        lambda: from_tlv(decode_one(padded), strictness=Strictness.BER), "BER"
    )
    assert from_tlv(decode_one(b"\x09\x04\x83\x01\xff\x01"), strictness=Strictness.BER) == 0.5
    assert list(violations(n, 101.0)) and not list(violations(n, 800.0))
    drawn = [random_value(f, seed) for seed in range(300)]
    for value in drawn:
        assert (
            list(violations(f, value)) == []
            and oer.decode_oer(f, oer.encode_oer(f, value)) == value
        )
    # drawn within the bounds, not filtered from other draws: binary32's subnormals and its far end
    assert any(0.0 < abs(v) < 2.0**-126 for v in drawn) and any(abs(v) > 2.0**80 for v in drawn)
    assert len({random_value(n, seed) for seed in range(100)}) > 20  # the narrow bounds too


def test_a_real_no_binary64_holds_is_refused_not_rounded_and_never_a_traceback():
    """This model carries a base-2 REAL as a binary64. BER admits values past it: one is refused
    by name, where it raised OverflowError (exponent 2000) or read as -0.0 (2^-1078). So is JER's
    number, which is base 2 there (X.697 23) and read as infinity or zero. A base-10 REAL is a
    Decimal, exact at any length and exponent the decimal library holds."""
    from decimal import Decimal

    from bcir.asn1 import jer
    from bcir.asn1.schema import Primitive

    for text in ("1e400", "-1E400", "1e-400", "-0.1e-400"):
        for rules in jer.JerRules:
            message = _refused(
                lambda t=text, r=rules: jer.decode_jer(t.encode(), Primitive(9, "R"), rules=r),
                f"JER {text}",
            )
            assert "binary64" in message, (text, rules, message)
    assert jer.decode_jer(b"0e-400", Primitive(9, "R"), rules=jer.JerRules.BASIC) == 0.0
    for hexs, why in (
        ("8107d001", "2^2000"),
        ("c1fbca01", "-2^-1078"),
        ("8000ffffffffffffffff", "a 64-bit mantissa"),
    ):
        message = _refused(lambda h=hexs: decode_real(bytes.fromhex(h)), why)
        assert "binary64" in message, (why, message)
        message = _refused(
            lambda h=hexs: from_tlv(
                decode_one(bytes([0x09, len(h) // 2]) + bytes.fromhex(h)),
                strictness=Strictness.BER,
            ),
            f"BER {why}",
        )
        assert "binary64" in message, (why, message)
    for text in ("1.E400", "-1.E-400", "123456789012345678901234567890123.E-5"):
        value = decode_real(b"\x03" + text.encode(), der=True)
        assert value == Decimal(text) and type(value) is Decimal
        assert encode_real(value) == b"\x03" + text.encode(), text
    for text in ("1.E99999999999999999999", "1.E-99999999999999999999"):
        field = b"\x03" + text.encode()
        assert "exponent" in _refused(lambda f=field: decode_real(f), f"decimal {text}")
    assert decode_real(bytes([0x03]) + b"0.E-400") == 0.0  # zero is zero at any exponent
    assert decode_real(bytes.fromhex("c1fbce01")) == -(2.0**-1074)  # the smallest subnormal
    assert "binary64" in _refused(lambda: decode_real(bytes.fromhex("c1fbcd01")), "-2^-1075")


def _extended_spelling(name: str, value, variant) -> bytes:
    """The extension bit set, then the unconstrained form of `value` (X.691 §13.1, and the SIZE
    clauses, which count such a one as if it had no SIZE): what an encoder writes for a value
    OUTSIDE the root, here spelling one inside it."""
    writer = per.BitWriter(variant)
    writer.put_bit(1)
    if name == "I":
        per._encode_unconstrained(writer, value)
    else:
        twin = per.BitWriter(variant)
        per._encode(twin, _types()[name + "u"], value, per.PerRules.CANONICAL)
        writer.align()  # the unconstrained length determinant is octet-aligned in ALIGNED
        writer.bits.extend(twin.bits)
    return writer.to_bytes()


def test_the_extension_bit_is_one_only_outside_the_root():
    """X.691 §13.1, §16.6, §17.3, §20.4, §30.4: a value inside the extension root takes the
    root form. The encoders set the bit only outside the root; the decoders read it set over a
    root value too -- a second spelling of every root value, which cgen's C already refused
    for INTEGER."""
    types = _types()
    cases = (  # (type, a value inside the root, one outside it)
        ("I", 3, 9),
        ("OS", b"ab", b"abcd"),
        ("VS", "abc", "abcdef"),
        ("BX", BitString(b"\xa0", 5), BitString(b"\xff\xf0", 4)),
        ("L", [True], [True, False, True]),
    )
    for name, inside, outside in cases:
        kind = types[name]
        for variant in (U, A):
            root = per.encode_per(kind, inside, variant=variant)
            assert not root[0] & 0x80, (name, variant, root.hex())  # zero inside the root
            far = per.encode_per(kind, outside, variant=variant)
            assert far[0] & 0x80, (name, variant, far.hex())  # one outside it
            assert per.decode_per(far, kind, variant=variant) == outside
            assert per.decode_per(root, kind, variant=variant) == inside
            second = _extended_spelling(name, inside, variant)
            message = _refused(
                lambda b=second, k=kind, v=variant: per.decode_per(b, k, variant=v),
                f"{name}: the bit set over a root value",
            )
            assert "root" in message and "extension bit is set" in message, (name, message)


def test_a_size_at_or_past_64k_is_held_on_both_sides():
    """§11.9's length range forgets an upper bound at or past 64K. The SIZE does not: 80000
    octets are outside `SIZE (0..70000, ...)`'s root (the bit is one) and outside
    `SIZE (0..70000)` altogether (refused both ways)."""
    types = _types()
    big = b"\x00" * 80000
    wide = per.encode_per(types["Wide"], big)
    assert wide[0] & 0x80 and per.decode_per(wide, types["Wide"]) == big
    assert "outside" in _refused(
        lambda: per.encode_per(types["WideFixed"], big), "80000 octets of SIZE (0..70000)"
    )
    writer = per.BitWriter(U)
    per._encode_length_and_payload(
        writer, len(big), 0, None, lambda start, stop: writer.put_octets(big[start:stop])
    )
    assert "outside" in _refused(
        lambda: per.decode_per(writer.to_bytes(), types["WideFixed"]),
        "reading 80000 octets as SIZE (0..70000)",
    )
    fits = b"\x00" * 70000
    assert per.decode_per(per.encode_per(types["WideFixed"], fits), types["WideFixed"]) == fits


def test_oer_writes_a_bit_strings_padding_as_zero_and_reads_no_other():
    """X.696 §13.2.2 and §13.3.3: the bits left over in the last octet are zeros, under both rules:
    clause 31.6 leaves BASIC-OER a NamedBitList's trailing 0 bits and nothing after the last bit."""
    types = _types()
    for name, clause, octets, bits in (
        ("B4", "13.2.2", "24", "20"),
        ("B", "13.3.3", "0205a7", "0205a0"),
    ):
        kind = types[name]
        for rules in (COER, BOER):
            assert clause in _refused(
                lambda k=kind, o=octets, r=rules: oer.decode_oer(k, bytes.fromhex(o), rules=r),
                f"{name}: a padding bit set",
            )
            value = oer.decode_oer(kind, bytes.fromhex(bits), rules=rules)
            assert oer.encode_oer(kind, value, rules=rules).hex() == bits, (name, value)


def test_cgens_codecs_hold_a_size_at_or_past_64k_too():
    """The same 64K bound on the generated-C rail: cgen's value checks read §11.9's pair, so its
    encoders wrote and its decoders read a count past `SIZE (0..70000)`. Every COER and UPER
    encoder and decoder of the string and the list now holds the count to 70000."""
    from bcir.asn1.cgen import COER as CGEN_COER
    from bcir.asn1.cgen import UPER as CGEN_UPER
    from bcir.asn1.cgen import generate

    types = compile_module(
        "W DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n"
        "S ::= SEQUENCE { o OCTET STRING (SIZE (0..70000)), "
        "l SEQUENCE (SIZE (0..70000)) OF BOOLEAN }\nEND\n",
        "w.asn1",
    ).module.types
    source = generate(types, ["S"], prefix="t_", rules=[CGEN_COER, CGEN_UPER]).source
    checks = [line.strip() for line in source.splitlines() if "> 70000u" in line]
    assert len(checks) == 8, checks  # {COER, UPER} x {encode, decode} x {o, l}
    assert sum("T_E_VALUE" in c for c in checks) == 4, checks  # the encoders refuse the value
    assert sum("T_E_MALFORMED" in c for c in checks) == 4, checks  # the decoders the octets


# --- IF-4b: cgen's OBJECT IDENTIFIER and RELATIVE-OID ---------------------------------------------

_OID_SRC = "T DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nS ::= SEQUENCE { id OBJECT IDENTIFIER, r RELATIVE-OID }\nEND\n"
_TWO_128 = bytes([0x84] + [0x80] * 17 + [0x00])  # 2^128 itself: 4 x 128^18, 19 groups
_OVER_128 = bytes([0x84] + [0x80] * 17 + [0x01])  # 2^128 + 1, past the oracle's decode bound
_TWENTY = bytes([0x81] + [0x80] * 18 + [0x00])  # 20 groups


def _coer_s(oid: bytes, rel: bytes) -> str:
    return (bytes([len(oid)]) + oid + bytes([len(rel)]) + rel).hex()


def test_cgen_carries_an_object_identifier_as_its_checked_contents_octets():
    """X.696 §21/§22 and X.691 §24/§25 send an OBJECT IDENTIFIER's X.690 contents octets after a
    length. cgen's C carries them as a slice -- no arc narrowed to a C integer, where the plan
    twin wrapped at 32 bits -- writes the oracle's octets, and holds the slice to what the
    oracle reads: one subidentifier at least, each in the fewest octets and closed, none past 2^128.
    Each verdict on damaged input is the oracle's."""
    import bcir.asn1.cgen as cgen
    from bcir.asn1.codec import Oid
    from bcir.tests.test_asn1_cgen import _ARENA, _schema_codec

    kind = compile_module(_OID_SRC, "t.asn1").module.types["S"]
    good = {"id": Oid((1, 2, 840, 113549)), "r": RelativeOid((5, 300))}
    least = {"id": Oid((1, 2)), "r": RelativeOid((0,))}
    # Raw contents for the encoder's own check: a C value no decoder hands back.
    bad = [b"\x80\x01", b"\x2a\x86", b"", _OVER_128, _TWENTY]
    real = cgen._oid_octets
    cgen._oid_octets = lambda k, v: bytes(v) if isinstance(v, bytes) else real(k, v)
    try:
        values = [good, least, {"id": _TWO_128, "r": RelativeOid((0,))}]
        values += [{"id": raw, "r": RelativeOid((0,))} for raw in bad]
        values += [{"id": Oid((1, 2)), "r": raw} for raw in bad]
        run = _schema_codec(_OID_SRC, "S", [cgen.COER, cgen.UPER], values)
    finally:
        cgen._oid_octets = real
    if run is None:
        return  # no C compiler on this host
    for index, value in enumerate(values[:2]):
        got = run([f"enc coer {index}", f"enc uper {index}"])
        want = [
            "OK " + oer.encode_oer(kind, value, rules=COER).hex(),
            "OK " + per.encode_per(kind, value).hex(),
        ]
        assert got == want, (value, got, want)
    assert run(["enc coer 2", "enc uper 2"])[0].startswith("OK")  # 2^128 itself is carried
    for index in range(3, len(values)):
        assert run([f"enc coer {index}", f"enc uper {index}"]) == ["ERR 4", "ERR 4"], values[index]
    # Decoding: each verdict the oracle's, on the oracle's octets and on damaged ones.
    for oid, rel in (
        (bytes.fromhex("2a864886f70d"), b"\x05\x82\x2c"),
        (b"\x2a", b"\x00"),
        (_TWO_128, b"\x00"),
        (b"\x80\x01", b"\x00"),
        (b"\x2a\x86", b"\x00"),
        (b"", b"\x00"),
        (_OVER_128, b"\x00"),
        (_TWENTY, b"\x00"),
        (b"\x2a", b""),
        (b"\x2a", b"\x80\x05"),
        (b"\x2a", b"\x05\x82"),
    ):
        octets = _coer_s(oid, rel)
        (got,) = run([f"dec coer {_ARENA} {octets}"])
        try:
            oer.decode_oer(kind, bytes.fromhex(octets), rules=COER)
            oracle = "OK"
        except Asn1Error:
            oracle = "ERR 3"
        assert got.split()[0] + ("" if got.startswith("OK") else " " + got.split()[1]) == oracle, (
            oid.hex(),
            rel.hex(),
            got,
            oracle,
        )
        if oracle == "OK":
            assert got.split()[2] == octets, (got, octets)  # read back, the same octets out


_TARGET = r"""#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "t_codec.h"
static _Alignas(64) uint8_t arena_mem[1 << 16];
static uint8_t out[1 << 16];
typedef int (*dec_fn)(const uint8_t *, size_t, t_@ROOT@ *, t_arena *);
typedef int (*enc_fn)(const t_@ROOT@ *, uint8_t *, size_t, size_t *);
#ifdef BCIR_VERSION_TOLERANT
static _Alignas(64) uint8_t arena2_mem[1 << 16];
static uint8_t out2[1 << 16];
/* What a codec wrote it reads back, and writes again to the same octets. */
static void fixed_point(dec_fn dec, enc_fn enc, size_t len) {
  t_@ROOT@ w;
  t_arena b;
  size_t len2 = 0;
  memset(&w, 0, sizeof w);
  b.base = arena2_mem; b.cap = sizeof arena2_mem; b.used = 0;
  if (dec(out, len, &w, &b) != 0) abort();
  if (enc(&w, out2, sizeof out2, &len2) != 0) abort();
  if (len2 != len || (len && memcmp(out2, out, len) != 0)) abort();
}
#endif
/* Each input under both rules: refused, or accepted and re-encoded to exactly itself -- a second
 * spelling of one value aborts exactly like a crash. An extensible type's decoders also read
 * other versions' encodings (a bitmap of fewer additions, an addition a newer version added,
 * skipped), which its encoders write in this version's spelling: built BCIR_VERSION_TOLERANT,
 * such an input is held to the fixed point instead. */
static void check_one(dec_fn dec, enc_fn enc, const uint8_t *data, size_t size) {
  t_@ROOT@ v;
  t_arena a;
  size_t len = 0;
  memset(&v, 0, sizeof v);
  a.base = arena_mem; a.cap = sizeof arena_mem; a.used = 0;
  if (dec(data, size, &v, &a) != 0) return;
  if (enc(&v, out, sizeof out, &len) != 0) abort();
  if (len == size && (size == 0 || memcmp(out, data, size) == 0)) return;
#ifdef BCIR_VERSION_TOLERANT
  fixed_point(dec, enc, len);
#else
  abort();
#endif
}
static void check(const uint8_t *data, size_t size) {
  check_one(t_coer_decode_@ROOT@, t_coer_encode_@ROOT@, data, size);
  check_one(t_uper_decode_@ROOT@, t_uper_encode_@ROOT@, data, size);
#ifdef BCIR_APER
  check_one(t_aper_decode_@ROOT@, t_aper_encode_@ROOT@, data, size);
#endif
}
"""
#: The fuzzer's entry, or the replay's: what drives a target's `check` (`_campaign`).
_TARGET_TAIL = r"""#ifdef BCIR_LIBFUZZER
int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) { check(data, size); return 0; }
#else
/* Without libFuzzer: the seeds, then deterministic mutations of them (xorshift), under ASan and
 * UBSan -- bit flips, truncations and insertions, the near misses a decoder has to refuse. */
#include <stdio.h>
static uint64_t s = 0x9e3779b97f4a7c15ULL;
static uint64_t next(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
int main(int argc, char **argv) {
  static uint8_t seeds[64][256], buf[300];
  size_t lens[64], count = 0, i;
  long runs = argc > 1 ? atol(argv[1]) : 0;
  char line[600];
  while (count < 64 && fgets(line, sizeof line, stdin)) {
    size_t n = 0, k;
    for (k = 0; line[k] && line[k + 1] && line[k] != '\n' && n < 256; k += 2) {
      unsigned byte;
      if (sscanf(line + k, "%2x", &byte) != 1) break;
      seeds[count][n++] = (uint8_t)byte;
    }
    lens[count++] = n;
  }
  for (i = 0; i < count; i++) check(seeds[i], lens[i]);
  for (; runs > 0 && count; runs--) {
    size_t pick = (size_t)(next() % count), n = lens[pick], m, edits = 1u + (size_t)(next() % 3u);
    memcpy(buf, seeds[pick], n);
    for (m = 0; m < edits; m++) {
      unsigned op = (unsigned)(next() % 4u);
      if (op == 0u && n) buf[next() % n] ^= (uint8_t)(1u << (next() % 8u));
      else if (op == 1u && n) n = (size_t)(next() % n);
      else if (op == 2u && n < sizeof buf) { buf[n++] = (uint8_t)next(); }
      else if (n) buf[next() % n] = (uint8_t)next();
    }
    check(buf, n);
  }
  puts("OK");
  return 0;
}
#endif
"""


def _campaign(
    text: str,
    root: str,
    values: list,
    runs: int,
    tolerant: bool = False,
    aper: bool = False,
    rules=None,
    seeds=None,
    target: str | None = None,
) -> str | None:
    """`root`'s COER and UPER codecs from cgen, each input decoded under both and an accepted one
    held to re-encode to itself. A libFuzzer campaign on the thorough tier where clang carries the
    fuzzer runtime; otherwise the same target under ASan and UBSan over deterministic mutations of
    the oracle's octets for `values`. Returns the mode that ran, or None without a compiler.
    `rules`, `seeds` and `target` (a `check` function, `_TARGET`'s by default) give another rule
    its own campaign: IF-5b's DER."""
    import shutil
    import subprocess
    import tempfile

    from bcir.asn1.cgen import APER as CGEN_APER
    from bcir.asn1.cgen import COER as CGEN_COER
    from bcir.asn1.cgen import UPER as CGEN_UPER
    from bcir.asn1.cgen import generate
    from bcir.toolchain import host_c_compiler

    types = compile_module(text, "c.asn1").module.types
    if rules is None:
        rules = [CGEN_COER, CGEN_UPER] + ([CGEN_APER] if aper else [])
    source = generate(types, [root], prefix="t_", rules=rules)
    if seeds is None:
        seeds = []
        for value in values:
            seeds.append(oer.encode_oer(types[root], value, rules=COER))
            seeds.append(per.encode_per(types[root], value))
            if aper:
                seeds.append(per.encode_per(types[root], value, variant=A))
    sanitize = ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-g", "-O1"]
    if tolerant:  # an extensible type: other versions' encodings held to the fixed point
        sanitize.append("-DBCIR_VERSION_TOLERANT")
    if aper:
        sanitize.append("-DBCIR_APER")
    with tempfile.TemporaryDirectory() as tmp:
        for name, body in (
            (source.header_name, source.header),
            ("t_codec.c", source.source),
            ("target.c", ((target or _TARGET) + _TARGET_TAIL).replace("@ROOT@", root)),
        ):
            with open(os.path.join(tmp, name), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(body)
        sources = [os.path.join(tmp, "target.c"), os.path.join(tmp, "t_codec.c")]
        root = os.path.join(os.path.dirname(__file__), "..", "..", "runtime", "c")
        sources += [os.path.join(root, n) for n in source.links]  # the UTF-8 rail, X.690's walker
        sanitize += ["-I", root]
        clang = shutil.which("clang")
        if os.environ.get("BCIR_THOROUGH") == "1" and clang:
            binary = os.path.join(tmp, "fuzz")
            built = subprocess.run(
                [clang, "-std=c11", "-DBCIR_LIBFUZZER", "-fsanitize=fuzzer", *sanitize,
                 "-I", tmp, *sources, "-o", binary],
                capture_output=True, text=True, timeout=600,
            )  # fmt: skip
            if built.returncode == 0:
                corpus = os.path.join(tmp, "corpus")
                os.mkdir(corpus)
                for i, seed in enumerate(seeds):
                    with open(os.path.join(corpus, f"s{i}"), "wb") as fh:
                        fh.write(seed)
                done = subprocess.run(
                    [binary, f"-runs={runs}", "-max_len=300", "-seed=1", corpus],
                    capture_output=True, text=True, timeout=900,
                )  # fmt: skip
                assert done.returncode == 0, done.stderr[-3000:]
                assert f"Done {runs} runs" in done.stderr, done.stderr[-500:]
                return "libfuzzer"
            assert "fuzzer" in built.stderr, built.stderr[-2000:]  # no runtime: replay below
        # The first compiler that builds the target with ASan and UBSan: a clang without its
        # compiler-rt (an LLVM that ships none) fails at the link, and gcc may carry them.
        binary = os.path.join(tmp, "replay")
        for cc in dict.fromkeys(c for c in (host_c_compiler(), shutil.which("gcc")) if c):
            built = subprocess.run(
                [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", *sanitize, "-I", tmp, *sources,
                 "-o", binary],
                capture_output=True, text=True, timeout=600,
            )  # fmt: skip
            if built.returncode == 0:
                break
            runtime = ("asan", "ubsan", "sanitize", "libclang_rt")
            assert any(word in built.stderr for word in runtime), built.stderr[-3000:]
        else:
            return None  # no compiler here (or none with a sanitizer runtime)
        done = subprocess.run(
            [binary, str(runs)],
            input="".join(seed.hex() + "\n" for seed in seeds),
            capture_output=True, text=True, timeout=900,
        )  # fmt: skip
        assert done.returncode == 0 and done.stdout.strip() == "OK", done.stderr[-3000:]
        return "replay"


def test_cgens_object_identifier_codecs_survive_a_sanitized_campaign():
    """IF-4's bar for a new construct: the generated decoders under ASan and UBSan (and libFuzzer
    on the thorough tier) refuse or accept-and-reproduce every input, never crash."""
    from bcir.asn1.codec import Oid

    text = (
        "T DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nS ::= SEQUENCE { id OBJECT IDENTIFIER, "
        "r RELATIVE-OID, l SEQUENCE (SIZE (0..4)) OF OBJECT IDENTIFIER, o OBJECT IDENTIFIER "
        "OPTIONAL }\nEND\n"
    )
    values = [
        {"id": Oid((1, 2, 840, 113549, 1, 1, 11)), "r": RelativeOid((5, 300)), "l": []},
        {
            "id": Oid((2, 999, 1 << 40)),
            "r": RelativeOid((0,)),
            "l": [Oid((0, 39)), Oid((1, 0, 0))],
            "o": Oid((2, 5, 29, 15)),
        },
    ]
    _campaign(text, "S", values, runs=200000)


# --- IF-4b: cgen's open types ----------------------------------------------------------------------

_OPEN_SRC = """T DEFINITIONS AUTOMATIC TAGS ::= BEGIN
ALG ::= CLASS { &id OBJECT IDENTIFIER UNIQUE, &Type OPTIONAL } WITH SYNTAX { ID &id [TYPE &Type] }
Algs ALG ::= { { ID { 1 2 840 113549 1 1 1 } TYPE NULL } | { ID { 1 2 840 10045 2 1 } TYPE OBJECT IDENTIFIER }, ... }
AI ::= SEQUENCE { algorithm ALG.&id({Algs}), parameters ALG.&Type({Algs}{@algorithm}) OPTIONAL }
END
"""


def test_cgen_carries_an_open_type_as_the_octets_the_oracle_passes_through():
    """X.691 §11.2 and X.696 §30: an open type is its contained value's octets under an
    unconstrained length, and the oracle passes them through on both rules. Open types were the
    first refusal for 197 corpus types once OBJECT IDENTIFIER was built (every X.509
    AlgorithmIdentifier); cgen carries one as a variable OCTET STRING with no SIZE."""
    from bcir.asn1.cgen import COER as CGEN_COER
    from bcir.asn1.cgen import UPER as CGEN_UPER
    from bcir.asn1.codec import Oid
    from bcir.tests.test_asn1_cgen import _ARENA, _schema_codec

    kind = compile_module(_OPEN_SRC, "t.asn1").module.types["AI"]
    values = [
        {"algorithm": Oid((1, 2, 840, 113549, 1, 1, 1)), "parameters": b"\x05\x00"},
        {
            "algorithm": Oid((1, 2, 840, 10045, 2, 1)),
            "parameters": bytes.fromhex("06082a8648ce3d030107"),
        },
        {"algorithm": Oid((1, 2, 840, 10045, 2, 1))},
    ]
    run = _schema_codec(_OPEN_SRC, "AI", [CGEN_COER, CGEN_UPER], values)
    if run is None:
        return  # no C compiler on this host
    for index, value in enumerate(values):
        coer = oer.encode_oer(kind, value, rules=COER).hex()
        uper = per.encode_per(kind, value).hex()
        assert run([f"enc coer {index}", f"enc uper {index}"]) == [f"OK {coer}", f"OK {uper}"]
        decoded = run([f"dec coer {_ARENA} {coer}", f"dec uper {_ARENA} {uper}"])
        assert [d.split()[2] for d in decoded] == [coer, uper], decoded
    # a length past the input: refused, as the oracle refuses it
    cut = oer.encode_oer(kind, values[0], rules=COER)[:-1].hex()
    assert run([f"dec coer {_ARENA} {cut}"]) == ["ERR 2"]
    _refused(lambda: oer.decode_oer(kind, bytes.fromhex(cut), rules=COER), "the oracle, cut")


def test_cgens_open_type_codecs_survive_a_sanitized_campaign():
    from bcir.asn1.codec import Oid

    values = [
        {"algorithm": Oid((1, 2, 840, 113549, 1, 1, 1)), "parameters": b"\x05\x00"},
        {"algorithm": Oid((1, 2, 840, 10045, 2, 1)), "parameters": b"\x06\x03\x2b\x81\x04" * 30},
    ]
    _campaign(_OPEN_SRC, "AI", values, runs=200000)


# --- IF-4c: one SET OF order for every canonical rail ------------------------------------------


def test_every_canonical_rule_reads_a_set_of_in_the_one_order_it_writes():
    """A SET OF is unordered, so a canonical encoding fixes the order: each element's own
    encoding, ascending, the shorter zero-padded (X.690 §11.6, X.696 §31.8, CANONICAL-PER). The
    encoders all sorted; CANONICAL-OER's decoder refused another order and CANONICAL-PER's read
    `02 02 01` as `[2, 1]`, a second spelling of the `02 01 02` it writes. One comparison,
    `values.set_of_order_break`, holds both decoders now; the BASIC rules still read any order."""
    from bcir.asn1.values import set_of_order_break

    types = compile_module(
        "T DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nS ::= SET OF INTEGER (0..255)\n"
        "F ::= SET SIZE (2) OF INTEGER (0..255)\nV ::= SET OF OCTET STRING\nEND\n",
        "t.asn1",
    ).module.types
    # `[b"\x01\x00", b"\x02"]`: its own encodings are `02 01 00` and `01 02`, the length first
    for name, value in (("S", [2, 1]), ("F", [2, 1]), ("V", [b"\x01\x00", b"\x02"])):
        kind = types[name]
        for variant in (U, A):
            unsorted = per.encode_per(kind, value, variant=variant, rules=per.PerRules.BASIC)
            assert "orders a SET OF" in _refused(
                lambda b=unsorted, v=variant, k=kind: per.decode_per(b, k, variant=v),
                f"CANONICAL-PER reading {name} unsorted",
            )
            assert (
                per.decode_per(unsorted, kind, variant=variant, rules=per.PerRules.BASIC) == value
            )
            canonical = per.encode_per(kind, value, variant=variant)
            assert per.decode_per(canonical, kind, variant=variant) == sorted(
                value, key=lambda x: per.encode_per(kind.element, x, variant=variant)
            )
        unsorted = oer.encode_oer(kind, value, rules=BOER)
        assert "orders a SET OF" in _refused(
            lambda b=unsorted, k=kind: oer.decode_oer(k, b, rules=COER), f"COER reading {name}"
        )
    # the comparison itself: the shorter zero-padded, equal encodings in order
    assert set_of_order_break([b"\x01", b"\x01\x00", b"\x02"]) is None
    assert set_of_order_break([b"\x01\x01", b"\x01"]) == 1
    assert set_of_order_break([b"\x00", b""]) is None and set_of_order_break([b"\x05"] * 3) is None


# --- IF-4c: cgen's SET and SET OF ------------------------------------------------------------------

_SET_SRC = """T DEFINITIONS AUTOMATIC TAGS ::= BEGIN
I ::= SET OF INTEGER (0..255)
E ::= SET OF SEQUENCE { a INTEGER (0..255) OPTIONAL, b OCTET STRING OPTIONAL }
S ::= SET { b [1] BOOLEAN, a [0] INTEGER (0..7), c [APPLICATION 3] NULL OPTIONAL }
R ::= SEQUENCE { i I, e E, s S }
END
"""


def test_cgen_writes_a_set_of_in_the_one_canonical_order_and_reads_no_other():
    """X.696 31.8 and CANONICAL-PER: a SET OF's elements ascending by each one's own encoding,
    the shorter zero-padded, equal ones kept. cgen's encoders sort what they have written in the
    output itself (they allocate nothing); its decoders refuse any other order, as the oracle does.
    `E`'s elements are the case a length-first comparison gets wrong: `{b ''AABB''H}` encodes
    `40 02 AA BB` under COER and sorts before `{a 5}`'s shorter `80 05`. A SET encodes its
    components in X.680 8.6's tag order: `c` (APPLICATION) before `a` [0] before `b` [1]."""
    from bcir.asn1.cgen import COER as CGEN_COER
    from bcir.asn1.cgen import UPER as CGEN_UPER
    from bcir.asn1.codec import NULL
    from bcir.tests.test_asn1_cgen import _ARENA, _schema_codec

    types = compile_module(_SET_SRC, "t.asn1").module.types
    kind = types["R"]
    values = [
        {
            "i": [3, 1, 2, 1],
            "e": [{"a": 5}, {"b": b"\xaa\xbb"}, {}],
            "s": {"b": True, "a": 5, "c": NULL},
        },
        {"i": [], "e": [{}, {}], "s": {"b": False, "a": 2}},
    ]
    run = _schema_codec(_SET_SRC, "R", [CGEN_COER, CGEN_UPER], values)
    if run is None:
        return  # no C compiler on this host
    for index, value in enumerate(values):
        coer = oer.encode_oer(kind, value, rules=COER).hex()
        uper = per.encode_per(kind, value).hex()
        assert run([f"enc coer {index}", f"enc uper {index}"]) == [f"OK {coer}", f"OK {uper}"]
        decoded = run([f"dec coer {_ARENA} {coer}", f"dec uper {_ARENA} {uper}"])
        assert [d.split()[2] for d in decoded] == [coer, uper], decoded
    # The oracle's own vectors for the parts: the sort and the tag order, pinned.
    assert oer.encode_oer(types["E"], values[0]["e"], rules=COER).hex() == "0103004002aabb8005"
    assert oer.encode_oer(types["S"], values[0]["s"], rules=COER).hex() == "8005ff"
    assert per.encode_per(types["S"], values[0]["s"]).hex() == "d8"
    # Out of order: each decoder's verdict is the oracle's, a refusal; in order, an acceptance.
    for value in (values[0], values[1]):
        for rule, enc, dec_oracle in (
            (
                "coer",
                lambda v: oer.encode_oer(kind, v, rules=BOER),
                lambda b: oer.decode_oer(kind, b, rules=COER),
            ),
            (
                "uper",
                lambda v: per.encode_per(kind, v, rules=per.PerRules.BASIC),
                lambda b: per.decode_per(b, kind),
            ),
        ):
            unsorted = enc(value).hex()  # BASIC keeps the order it is given
            (got,) = run([f"dec {rule} {_ARENA} {unsorted}"])
            try:
                dec_oracle(bytes.fromhex(unsorted))
                oracle = "OK"
            except Asn1Error:
                oracle = "ERR 3"
            assert (got.split()[0] if got.startswith("OK") else got) == oracle, (rule, got)
    # `[3, 1, 2, 1]` is out of order, `[]` and `[{}, {}]` are not: both verdicts were reached
    assert oer.encode_oer(kind, values[0], rules=BOER) != oer.encode_oer(kind, values[0])


def test_two_roots_that_name_one_type_share_one_codec():
    """`DistinguishedName ::= RDNSequence`: two roots, one C type. Each root defined the
    codec's entry points again -- C that does not compile, once SET OF made X.509's names
    reachable (IF-4c's cgen differential found it)."""
    from bcir.asn1.cgen import COER as CGEN_COER
    from bcir.asn1.cgen import UPER as CGEN_UPER
    from bcir.asn1.cgen import generate

    types = compile_module(
        "T DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nA ::= SEQUENCE { x INTEGER (0..7) }\nB ::= A\n"
        "C ::= SEQUENCE OF A\nEND\n",
        "t.asn1",
    ).module.types
    source = generate(types, ["A", "B", "C"], prefix="t_", rules=[CGEN_COER, CGEN_UPER])
    for name in ("coer_encode_A", "coer_decode_A", "uper_encode_A", "uper_decode_A"):
        assert source.source.count(f"int t_{name}(") == 1, name
        assert source.header.count(f"int t_{name}(") == 1, name
    assert len(source.entry_points) == len(set(source.entry_points)) == 8, source.entry_points


def test_cgens_set_codecs_survive_a_sanitized_campaign():
    from bcir.asn1.codec import NULL

    values = [
        {
            "i": [9, 3, 3, 250],
            "e": [{"a": 5, "b": b"x" * 20}, {"b": b"\xaa\xbb"}, {}, {"a": 0}],
            "s": {"b": True, "a": 7, "c": NULL},
        }
    ]
    _campaign(_SET_SRC, "R", values, runs=200000)


# --- IF-4d: cgen's DEFAULT ---------------------------------------------------------------------------

_DEFAULT_SRC = """T DEFINITIONS AUTOMATIC TAGS ::= BEGIN
ALG ::= CLASS { &id OBJECT IDENTIFIER UNIQUE, &Type OPTIONAL } WITH SYNTAX { ID &id [TYPE &Type] }
Algs ALG ::= { { ID { 1 3 14 3 2 26 } TYPE NULL } | { ID { 2 16 840 1 101 3 4 2 1 } TYPE NULL }, ... }
AI ::= SEQUENCE { algorithm ALG.&id({Algs}), parameters ALG.&Type({Algs}{@algorithm}) OPTIONAL }
sha1 AI ::= { algorithm { 1 3 14 3 2 26 } }
S ::= SEQUENCE { a INTEGER (0..7) DEFAULT 3, b BOOLEAN DEFAULT FALSE, c OCTET STRING DEFAULT 'AB'H,
  l SEQUENCE OF INTEGER (0..7) DEFAULT {}, h AI DEFAULT sha1, z BOOLEAN }
END
"""


def test_cgen_omits_a_default_and_reads_its_second_spelling_as_the_oracle_does():
    """X.696 31.9 and X.691 19.5's canonical rule: a component equal to its DEFAULT is absent,
    and present-and-equal is a second spelling the canonical decoders refuse. cgen's C holds a
    DEFAULT member's value always: the encoder compares it with a generated constant (a SEQUENCE
    default -- an AlgorithmIdentifier, as RSASSA-PSS's -- through generated equality), and the
    decoder fills the constant in when the component is absent."""
    from bcir.asn1.cgen import COER as CGEN_COER
    from bcir.asn1.cgen import UPER as CGEN_UPER
    from bcir.asn1.codec import Oid
    from bcir.tests.test_asn1_cgen import _ARENA, _schema_codec

    kind = compile_module(_DEFAULT_SRC, "t.asn1").module.types["S"]
    sha256 = {"algorithm": Oid((2, 16, 840, 1, 101, 3, 4, 2, 1)), "parameters": b"\x05\x00"}
    values = [
        {"z": True},  # every DEFAULT absent
        {"a": 3, "b": False, "c": b"\xab", "l": [], "h": {"algorithm": Oid((1, 3, 14, 3, 2, 26))},
         "z": False},  # every DEFAULT given its default value: still absent
        {"a": 5, "b": True, "c": b"", "l": [1, 2], "h": sha256, "z": True},  # every one present
    ]  # fmt: skip
    run = _schema_codec(_DEFAULT_SRC, "S", [CGEN_COER, CGEN_UPER], values)
    if run is None:
        return  # no C compiler on this host
    encodings = []
    for index, value in enumerate(values):
        coer = oer.encode_oer(kind, value, rules=COER).hex()
        uper = per.encode_per(kind, value).hex()
        encodings.append((coer, uper))
        assert run([f"enc coer {index}", f"enc uper {index}"]) == [f"OK {coer}", f"OK {uper}"]
        decoded = run([f"dec coer {_ARENA} {coer}", f"dec uper {_ARENA} {uper}"])
        assert [d.split()[2] for d in decoded] == [coer, uper], decoded
    assert encodings[1][0] == encodings[0][0].replace("ff", "00", 1)  # only `z` differs
    # Present and equal: the BASIC rule's spelling of value 1, which writes what it is given.
    spelled = per.encode_per(kind, values[1], rules=per.PerRules.BASIC).hex()
    (got,) = run([f"dec uper {_ARENA} {spelled}"])
    _refused(lambda: per.decode_per(bytes.fromhex(spelled), kind), "the oracle, present and equal")
    assert got == "ERR 3", got
    # The same octets with each DEFAULT present but different are read, by both.
    assert per.decode_per(bytes.fromhex(encodings[2][1]), kind)["a"] == 5


def test_cgens_default_codecs_survive_a_sanitized_campaign():
    from bcir.asn1.codec import Oid

    values = [
        {"z": True},
        {"a": 6, "b": True, "c": b"xyz", "l": [7], "z": False,
         "h": {"algorithm": Oid((2, 16, 840, 1, 101, 3, 4, 2, 1)), "parameters": b"\x05\x00"}},
    ]  # fmt: skip
    _campaign(_DEFAULT_SRC, "S", values, runs=200000)


def test_per_holds_every_character_to_the_effective_alphabet_and_raises_nothing_else():
    """X.691 30.5.4 on the oracle's PER: the renumbered path looked a character up unguarded,
    so a NumericString `a` raised KeyError writing, and an unused code (NumericString's 11..15 in
    four bits, a FROM alphabet's) raised KeyError READING a peer's octets; the natural path held
    a character only to the type's code range, so PrintableString -- spelled in 7-bit natural
    codes -- carried `!` and `*` both ways. `per.char_code` and `per.char_of` hold every
    character to the effective alphabet now, on both paths. G has a space in its repertoire and
    not in its alphabet, whose 94 characters keep their natural codes."""
    types = compile_module(
        "T DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nP ::= PrintableString\nN ::= NumericString\n"
        'F ::= IA5String (FROM ("A".."Z"))\nV ::= VisibleString\n'
        'G ::= VisibleString (FROM ("!".."~"))\nEND\n',
        "t.asn1",
    ).module.types
    for name, bad in (
        ("N", "12a"),
        ("F", "Ab"),
        ("P", "AB!"),
        ("P", "a*b"),
        ("G", "a b"),
        ("V", "a\x7f"),
    ):
        message = _refused(lambda n=name, b=bad: per.encode_per(types[n], b), f"{name} {bad!r}")
        assert "alphabet" in message or "repertoire" in message, message
    for name, code, width in (("P", 33, 7), ("N", 15, 4), ("F", 30, 5), ("G", 32, 7)):
        writer = per.BitWriter(U)
        writer.put_bits(1, 8)
        writer.put_bits(code, width)
        message = _refused(
            lambda n=name, w=writer: per.decode_per(w.to_bytes(), types[n]), f"{name} code {code}"
        )
        assert "alphabet" in message or "repertoire" in message, message
    for name, good in (("P", "Hello, World."), ("N", "12 34"), ("F", "ABC"), ("V", "a~ b")):
        for variant in (U, A):
            octets = per.encode_per(types[name], good, variant=variant)
            assert per.decode_per(octets, types[name], variant=variant) == good


def test_every_rail_holds_a_string_to_one_repertoire():
    """`values.char_admitted`, one predicate for DER, OER and PER: VisibleString is 32..126 (the
    X.690 rail held it to 0..127, so DER carried `\\x01` PER refused); BMPString is U+0000..U+FFFD
    (DER carried an astral character through a UTF-16 surrogate pair PER refused, and X.680 41.15
    leaves U+FFFE and U+FFFF out); no surrogate is a character (PER read U+D800 into a BMPString
    and a UniversalString, values no other rail can encode); and a UniversalString code past
    U+10FFFF is refused, where PER raised ValueError."""
    from bcir.asn1.codec import Strictness, encode_tlv
    from bcir.asn1.schema import Primitive
    from bcir.asn1.tags import Universal
    from bcir.asn1.tlv import decode_one

    visible = Primitive(Universal.VISIBLE_STRING, "V")
    bmp = Primitive(Universal.BMP_STRING, "B")
    universal = Primitive(Universal.UNIVERSAL_STRING, "U")
    for kind, bad, good in (
        (visible, "a\x01", "a~"),
        (bmp, "\U0001f600", "hé\ufffd"),
        (bmp, "hé\uffff", "\ue000"),
        (bmp, "\ufffe", "\ud7ff"),
        (universal, "\ud800", "\U0001f600"),
    ):
        for rule, encode in (
            ("DER", lambda k, v: encode_tlv(k.encode(v))),
            ("COER", lambda k, v: oer.encode_oer(k, v, rules=COER)),
            ("UPER", lambda k, v: per.encode_per(k, v)),
        ):
            _refused(lambda e=encode, k=kind, b=bad: e(k, b), f"{rule} {kind.name} {bad!r}")
            encode(kind, good)
    # DER's decoder holds the same set: an astral character in two BMP units, the last BMP code, a
    # control in Visible
    for kind, octets in ((bmp, "1e04d83dde00"), (bmp, "1e02ffff"), (visible, "1a026101")):
        _refused(
            lambda k=kind, o=octets: k.decode(
                decode_one(bytes.fromhex(o)), strictness=Strictness.BER
            ),
            f"BER {kind.name} {octets}",
        )
    for kind, code, width in (
        (bmp, 0xD800, 16),
        (bmp, 0xFFFE, 16),
        (universal, 0xD800, 32),
        (universal, 0x110000, 32),
    ):
        writer = per.BitWriter(U)
        writer.put_bits(1, 8)
        writer.put_bits(code, width)
        _refused(
            lambda k=kind, w=writer: per.decode_per(w.to_bytes(), k), f"PER {kind.name} {code}"
        )


# --- IF-4e: cgen's restricted strings and times ---------------------------------------------------

_STR_SRC = """T DEFINITIONS AUTOMATIC TAGS ::= BEGIN
S ::= SEQUENCE {
  n NumericString (SIZE (1..8)), p PrintableString, i IA5String (SIZE (3)),
  v VisibleString (FROM ("A".."F")), w VisibleString (SIZE (2)) (FROM ("A".."F")),
  b BMPString (SIZE (0..4)), u UniversalString, t UTF8String, g GraphicString,
  utc UTCTime, gen GeneralizedTime, l SEQUENCE (SIZE (0..2)) OF IA5String OPTIONAL }
END
"""

#: One field each: (type, [(COER contents, UPER octets or None)], the oracle decides the verdict).
_STR_DAMAGE = (
    ("NumericString", [b"12 3", b"1a", b""], ["042314", "01f0"]),
    ("PrintableString", [b"A b", b"A*", b"\x00"], ["012a"]),
    ("IA5String", [b"\x7f", b"\x80"], ["0180"]),
    ("VisibleString", [b" ~", b"\x1f", b"\x7f"], ["017f"]),
    ("VisibleString (SIZE (1)) (FROM (\"A\"..\"F\"))", [b"F", b"G"], ["c0", "a0", "e0"]),
    ("BMPString", [b"\x00\xe9", b"\xd8\x00", b"\x00", b"\xff\xfd", b"\xff\xfe", b"\xff\xff"],
                  ["01d800", "01ffff"]),
    ("UniversalString", [b"\x00\x01\xf6\x00", b"\x00\x11\x00\x00", b"\x00\x00\xdf\xff", b"\x00\x00\x00"], []),
    ("UTF8String", [b"\xf0\x9f\x98\x80", b"\xc0\x80", b"\xed\xa0\x80", b"\xf4\x90\x80\x80", b"\xe2\x82"], []),
    ("UTCTime", [b"991231235959Z", b"9912312359Z", b"991331235959Z", b"991231235960Z", b"991231235959+0100"], []),
    ("GeneralizedTime", [b"20241231235959Z", b"20241231235959.1Z", b"20241231235959.10Z",
                         b"20241231235959.Z", b"20240230000000Z", b"2024123123Z",
                         b"20161231235960Z", b"20161231235961Z"], []),
)  # fmt: skip


def test_cgen_writes_each_restricted_string_and_time_as_the_oracle_does_and_reads_no_other():
    """X.696 §27 sends a known-multiplier string's characters after a length (none when the SIZE
    is fixed); X.691 §30 packs each one in the effective alphabet's bits -- an index into the
    alphabet when its codes do not fit (`FROM ("A".."F")`: three bits, 'A' is 0). cgen's C carries
    each string as its contents octets (UTF-8 for the UTF-8 types), writes the oracle's octets,
    and holds what it reads to the oracle's one repertoire: no overlong or surrogate UTF-8, no
    surrogate or code past U+10FFFF, no character outside the alphabet, no index past it, and a
    time in DER's one spelling (X.690 11.7/11.8: seconds present, no trailing fraction zero, Z)."""
    from bcir.asn1.admit import violations
    from bcir.asn1.cgen import COER as CGEN_COER
    from bcir.asn1.cgen import UPER as CGEN_UPER
    from bcir.tests.test_asn1_cgen import _ARENA, _schema_codec

    kind = compile_module(_STR_SRC, "t.asn1").module.types["S"]
    values = [
        {"n": "0 9", "p": "Az09 '()+,-./:=?", "i": "abc", "v": "", "w": "FA", "b": "hé\ufffd",
         "u": "\U0001f600x", "t": "€\U0010ffff", "g": "", "utc": "991231235959Z",
         "gen": "20241231235959.125Z", "l": ["", "\x00\x7f"]},
        {"n": "1", "p": "", "i": "\x00\x01\x7f", "v": "ABCDEF" * 30, "w": "AA", "b": "",
         "u": "", "t": "", "g": "x", "utc": "000101000000Z", "gen": "19700101000000Z"},
    ]  # fmt: skip
    run = _schema_codec(_STR_SRC, "S", [CGEN_COER, CGEN_UPER], values)
    if run is None:
        return  # no C compiler on this host
    for index, value in enumerate(values):
        coer = oer.encode_oer(kind, value, rules=COER).hex()
        uper = per.encode_per(kind, value).hex()
        assert run([f"enc coer {index}", f"enc uper {index}"]) == [f"OK {coer}", f"OK {uper}"]
        decoded = run([f"dec coer {_ARENA} {coer}", f"dec uper {_ARENA} {uper}"])
        assert [d.split()[2] for d in decoded] == [coer, uper], decoded
    # The renumbered alphabet: `w` "FA" is indices 5 and 0, three bits each.
    w_only = compile_module(
        'T DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nW ::= VisibleString (SIZE (2)) (FROM ("A".."F"))\nEND\n',
        "t.asn1",
    ).module.types["W"]
    assert per.encode_per(w_only, "FA").hex() == "a0"
    # Damaged input, one field at a time: each decoder's verdict is the oracle's, and the checker's
    # of an alphabet that COER does not see.
    reached = set()
    for body, contents, uper_hex in _STR_DAMAGE:
        src = f"T DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nS ::= SEQUENCE {{ x {body} }}\nEND\n"
        one = compile_module(src, "t.asn1").module.types["S"]
        drive = _schema_codec(src, "S", [CGEN_COER, CGEN_UPER])
        fixed = "SIZE (1)" in body
        cases = [("coer", ((b"" if fixed else bytes([len(c)])) + c).hex()) for c in contents]
        cases += [("uper", h) for h in uper_hex]
        for rule, octets in cases:
            (got,) = drive([f"dec {rule} {_ARENA} {octets}"])
            try:
                if rule == "coer":
                    value = oer.decode_oer(one, bytes.fromhex(octets), rules=COER)
                else:
                    value = per.decode_per(bytes.fromhex(octets), one)
                oracle = "ERR 3" if violations(one, value) else "OK"
            except Asn1Error:
                oracle = "ERR 3"
            verdict = "OK" if got.startswith("OK") else got
            assert verdict == oracle, (body, rule, octets, got, oracle)
            if oracle == "OK":
                assert got.split()[2] == octets, (body, rule, got, octets)
            reached.add(oracle)
    assert reached == {"OK", "ERR 3"}, reached


def test_cgens_string_codecs_survive_a_sanitized_campaign():
    values = [
        {"n": "12345678", "p": "Hello World", "i": "a\x00z", "v": "FEED", "w": "BE", "b": "€€",
         "u": "\U0001f600", "t": "ascii é \U0001f600", "g": "g", "utc": "491231235959Z",
         "gen": "20241231235959.5Z", "l": ["x", "yz"]},
    ]  # fmt: skip
    _campaign(_STR_SRC, "S", values, runs=200000)


#: Spelled as DER spells a time, naming no instant: month 13, 30 February, 29 February of a
#: common year (2100 is one; 2000 is not), hour 24, minute 60, a UTCTime's second 60 and a
#: GeneralizedTime's 61.
_NO_INSTANT = (
    ("UTCTime", "991331235959Z"), ("UTCTime", "990230000000Z"), ("UTCTime", "990229000000Z"),
    ("UTCTime", "991231240000Z"), ("UTCTime", "991231236000Z"), ("UTCTime", "991231235960Z"),
    ("UTCTime", "990001000000Z"), ("UTCTime", "990100000000Z"),
    ("GeneralizedTime", "20241301000000Z"), ("GeneralizedTime", "20240230000000Z"),
    ("GeneralizedTime", "21000229000000Z"), ("GeneralizedTime", "20241231240000.5Z"),
    ("GeneralizedTime", "20240431000000Z"), ("GeneralizedTime", "20161231235961Z"),
)  # fmt: skip
#: The 60th second is a leap second's, which ISO 8601 has and 47.3 b) 2) keeps from a UTCTime.
_AN_INSTANT = (("UTCTime", "000229000000Z"), ("GeneralizedTime", "20000229235959.9Z"),
               ("GeneralizedTime", "19991231235959Z"), ("UTCTime", "161231235959Z"),
               ("GeneralizedTime", "20161231235960Z"), ("GeneralizedTime", "20240101000060.5Z"))  # fmt: skip


def test_every_rail_holds_a_time_to_one_calendar():
    """X.680 46.3 and 47.3: a GeneralizedTime or UTCTime is a calendar date and a time of day.
    Every codec checked only the spelling -- `991331235959Z` (month 13) was written and read
    by DER, PER, OER, XER and JER alike, and passed the C DER checker -- while the constraint
    checker (`admit.py`) refused it: two predicates (L14). Now there is one,
    `values.time_violation`, and the C twins (`bcir_asn1.c`, cgen's prelude) spell the same."""
    import tempfile

    from bcir.asn1 import admit, jer, xer
    from bcir.asn1.codec import encode_tlv
    from bcir.asn1.der import is_der
    from bcir.asn1.schema import Primitive
    from bcir.asn1.tags import Universal
    from bcir.asn1.tlv import decode_one
    from bcir.asn1.values import time_violation

    kinds = {
        "UTCTime": Primitive(Universal.UTC_TIME, "U"),
        "GeneralizedTime": Primitive(Universal.GENERALIZED_TIME, "G"),
    }
    encoders = {
        "DER": lambda k, v: encode_tlv(k.encode(v)),
        "COER": lambda k, v: oer.encode_oer(k, v, rules=COER),
        "UPER": lambda k, v: per.encode_per(k, v),
        "APER": lambda k, v: per.encode_per(k, v, variant=per.PerVariant.ALIGNED),
        "XER": lambda k, v: xer.encode_xer(k, v),
        "CXER": lambda k, v: xer.encode_xer(k, v, rules=xer.XerRules.CANONICAL),
        "JER": lambda k, v: jer.encode_jer(k, v),
    }
    decoders = {
        "DER": lambda k, t: k.decode(decode_one(encode_tlv_time(k, t)), strictness=Strictness.DER),
        "BER": lambda k, t: k.decode(decode_one(encode_tlv_time(k, t)), strictness=Strictness.BER),
        "COER": lambda k, t: oer.decode_oer(k, bytes([len(t)]) + t.encode(), rules=COER),
        "UPER": lambda k, t: per.decode_per(uper_time(t), k),
        "XER": lambda k, t: xer.decode_xer(xer_time(k, t), k, rules=xer.XerRules.BASIC),
        "CXER": lambda k, t: xer.decode_xer(xer_time(k, t), k),
        "JER": lambda k, t: jer.decode_jer(f'"{t}"'.encode(), k, rules=jer.JerRules.BASIC),
        "CJER": lambda k, t: jer.decode_jer(f'"{t}"'.encode(), k),
    }

    def encode_tlv_time(k, text: str) -> bytes:
        tag = 0x17 if k.universal == Universal.UTC_TIME else 0x18
        return bytes([tag, len(text)]) + text.encode()

    def xer_time(k, text: str) -> bytes:
        name = xer.xml_type_name(k)
        return f"<{name}>{text}</{name}>".encode()

    def uper_time(text: str) -> bytes:
        writer = per.BitWriter(U)
        writer.put_bits(len(text), 8)
        for ch in text:
            writer.put_bits(ord(ch), 7)
        return writer.to_bytes()

    for name, text in _NO_INSTANT + _AN_INSTANT:
        kind = kinds[name]
        good = (name, text) in _AN_INSTANT
        assert (time_violation(kind.universal, text) is None) == good, text
        assert admit.admits(kind, text) == good, text
        for rule, encode in encoders.items():
            if good:
                encode(kind, text)
            else:
                _refused(lambda e=encode, k=kind, t=text: e(k, t), f"{rule} encodes {text}")
        for rule, decode in decoders.items():
            if good:
                assert decode(kind, text) == text, (rule, text)
            else:
                _refused(lambda d=decode, k=kind, t=text: d(k, t), f"{rule} decodes {text}")
        assert is_der(decode_one(encode_tlv_time(kind, text))) == good, text
    # The C DER checker gives the oracle's verdict, octet for octet.
    from bcir.tests.test_c_asn1 import _build, _c_view

    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return  # no C compiler on this host
        for name, text in _NO_INSTANT + _AN_INSTANT:
            raw = encode_tlv_time(kinds[name], text)
            _nodes, validate, der, _typed = _c_view(exe, tmp, raw)
            assert validate == "ok", (text, validate)  # a BER time: no calendar in clause 8
            assert (der == "ok") == ((name, text) in _AN_INSTANT), (text, der)


#: REAL contents, each X.690 §11.3's one spelling (True) or not (False).
_DER_REALS = (
    ("", True), ("800001", True), ("c00001", True), ("808001", True), ("8107d001", True),
    ("40", True), ("41", True), ("42", True), ("43", True),
    ("80ff02", False), ("800000", False), ("8000", False), ("81000101", False),
    ("81ff8001", False), ("900101", False), ("840001", False), ("8300", False), ("8200", False),
    ("44", False), ("4000", False), ("0331", False), ("02312e35", False),
    # 8.5.7.4 d)'s counted exponent: DER's for four octets and more, a second spelling below that
    ("83040100000001", True), ("8301ff01", False), ("830300000101", False), ("830200ff01", False),
)  # fmt: skip
_DER_DECIMALS = (
    ("1.E1", True), ("15.E-1", True), ("123.E+0", True), ("-25.E-1", True), ("5.E-324", True),
    ("1.5E-1", False), ("15,E-1", False), ("15.e-1", False), ("150.E-2", False),
    ("+15.E-1", False), ("1.E0", False), ("1.E-0", False), ("1.E01", False), (" 15.E-1", False),
    ("15.E-1 ", False), ("1.E+00", False), ("01.E1", False), ("1.", False), ("1.E", False),
    ("1.E-", False), ("-.E1", False),
)  # fmt: skip


def test_der_has_one_real_spelling_on_both_checkers_and_reads_its_own_decimal():
    """X.690 §11.3.2.5: the mantissa's last digit, then FULL STOP, then E -- `15.E-1` is 1.5.
    The DER decoder asked for a digit after the point: it refused `1.E+1`, what
    `encode_real_decimal` writes, and read `1.5E-1` and `15,E-1`, which are not DER. The DER
    checker asked the decoder, and so called 2^2000's one spelling not DER because binary64
    cannot hold it; the C checker held a REAL to no clause-11 rule at all. One predicate,
    `values.real_der_violation`, decides the spelling for the decoder and both checkers."""
    import random
    import tempfile

    from bcir.asn1.der import is_der
    from bcir.asn1.values import encode_real_decimal, real_der_violation

    cases = [(bytes.fromhex(h), good) for h, good in _DER_REALS]
    cases += [(b"\x03" + text.encode(), good) for text, good in _DER_DECIMALS]
    for content, good in cases:
        tlv = bytes([0x09, len(content)]) + content
        assert (real_der_violation(content) is None) == good, content
        assert is_der(decode_one(tlv)) == good, content
        if not good:
            _refused(lambda c=content: decode_real(c, der=True), content.hex())
    # The decoder still refuses what binary64 cannot hold, after the spelling passes.
    assert "binary64" in _refused(
        lambda: decode_real(bytes.fromhex("8107d001"), der=True), "2^2000"
    )
    rng = random.Random(11)
    floats = [10.0, 1.5, 0.1, 123.0, -2.5, 1e300, 5e-324, 2.0**-1074, 1.7976931348623157e308]
    floats += [rng.uniform(-1e6, 1e6) for _ in range(200)] + [rng.random() * 10.0 ** rng.randint(-300, 300) for _ in range(200)]  # fmt: skip
    for value in floats:
        for octets in (encode_real(value), encode_real_decimal(value)):
            assert real_der_violation(octets) is None, (value, octets)
            back = decode_real(octets, der=True)
            assert float(back) == value and encode_real(back) == octets, (value, octets)
    from bcir.tests.test_c_asn1 import _build, _c_view

    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return  # no C compiler on this host
        extra = [(encode_real_decimal(v), True) for v in floats[:40]]
        for content, good in cases + extra:
            tlv = bytes([0x09, len(content)]) + content
            _nodes, validate, der, _typed = _c_view(exe, tmp, tlv)
            assert validate == "ok", (content, validate)
            assert (der == "ok") == good, (content, der)


def test_a_bit_strings_padding_is_no_value_on_any_rail():
    """X.690 11.2.1, X.696 13 and X.697 24 write the bits after a BIT STRING's last as zero. A
    value with one set was two values to the rails: DER and PER cleared it, OER and the
    constraint checker refused it, JER wrote it into its hex (`"81"` of 4 bits, a second
    spelling under CANONICAL-JER, which read it back), and the BER decoder handed it back set,
    a value no encoder then wrote. One predicate (`values.padding_set`): every encoder and the
    checker refuse it, every canonical decoder refuses the octets, and so do BASIC-OER and BASIC-JER,
    whose clauses (X.696 13.2.2 and 13.3.3, X.697 24.2.1) leave a sender no other form; BER clears it
    (8.6.2.4)."""
    from bcir.asn1 import admit, jer, xer
    from bcir.asn1.codec import encode_tlv
    from bcir.asn1.schema import Primitive
    from bcir.asn1.tags import Universal
    from bcir.asn1.values import BitString

    kind = Primitive(Universal.BIT_STRING, "B")
    set_bit, clear = BitString(b"\x81", 4), BitString(b"\x80", 4)
    encoders = {
        "DER": lambda v: encode_tlv(kind.encode(v)),
        "COER": lambda v: oer.encode_oer(kind, v, rules=COER),
        "BOER": lambda v: oer.encode_oer(kind, v, rules=BOER),
        "UPER": lambda v: per.encode_per(kind, v),
        "BASIC-UPER": lambda v: per.encode_per(kind, v, rules=per.PerRules.BASIC),
        "XER": lambda v: xer.encode_xer(kind, v, rules=xer.XerRules.BASIC),
        "CXER": lambda v: xer.encode_xer(kind, v),
        "JER": lambda v: jer.encode_jer(kind, v, rules=jer.JerRules.BASIC),
        "CJER": lambda v: jer.encode_jer(kind, v),
    }
    for rule, encode in encoders.items():
        _refused(lambda e=encode: e(set_bit), f"{rule} writing a set padding bit")
        encode(clear)
    assert not admit.admits(kind, set_bit) and admit.admits(kind, clear)
    hexed = b'{"value":"81","length":4}'
    for rule, read in (
        ("DER", lambda: from_tlv(decode_one(bytes.fromhex("03020481")), strictness=Strictness.DER)),
        ("COER", lambda: oer.decode_oer(kind, bytes.fromhex("020481"), rules=COER)),
        ("BOER", lambda: oer.decode_oer(kind, bytes.fromhex("020481"), rules=BOER)),
        ("CJER", lambda: jer.decode_jer(hexed, kind)),
        ("JER", lambda: jer.decode_jer(hexed, kind, rules=jer.JerRules.BASIC)),
    ):
        _refused(read, f"{rule} reading a set padding bit")
    ber = decode_one(bytes.fromhex("03020481"))
    assert from_tlv(ber, strictness=Strictness.BER) == clear


def test_arcs_that_no_contents_octets_hold_are_no_value_on_any_rail():
    """X.690 8.19.4 packs an OBJECT IDENTIFIER's first two arcs into one subidentifier, so there are two
    at least, the first is 0, 1 or 2, and the second is below 40 under 0 and 1; a RELATIVE-OID has one at
    least (X.680 33.3). JER, XER and GSER wrote `1`, `3.1` and `1.40` and read them back, values no BER,
    PER or OER encoding has, and the binary rails wrote and read a RELATIVE-OID of no arc, which no text
    spells. One predicate (`values.oid_violation`), asked by the checker and by every rail both ways."""
    from bcir.asn1 import admit, gser, jer, xer
    from bcir.asn1.codec import Oid, encode_tlv
    from bcir.asn1.schema import Primitive
    from bcir.asn1.tags import Universal

    identifier = Primitive(Universal.OBJECT_IDENTIFIER, "O")
    relative = Primitive(Universal.RELATIVE_OID, "R")

    def element(kind, text):
        name = "OBJECT_IDENTIFIER" if kind is identifier else "RELATIVE_OID"
        return f"<{name}>{text}</{name}>".encode()

    writers = {
        "DER": lambda k, v: encode_tlv(k.encode(v)),
        "COER": lambda k, v: oer.encode_oer(k, v, rules=COER),
        "UPER": per.encode_per,
        "CXER": xer.encode_xer,
        "CJER": jer.encode_jer,
        "GSER": gser.encode_gser,
    }
    readers = {
        "CJER": lambda k, text: jer.decode_jer(f'"{text}"'.encode(), k),
        "JER": lambda k, text: jer.decode_jer(f'"{text}"'.encode(), k, rules=jer.JerRules.BASIC),
        "CXER": lambda k, text: xer.decode_xer(element(k, text), k),
        "XER": lambda k, text: xer.decode_xer(element(k, text), k, rules=xer.XerRules.BASIC),
        "GSER": lambda k, text: gser.decode_gser(text.encode(), k),
    }
    for kind, value, words in (
        (identifier, Oid((1,)), "at least two components"),
        (identifier, Oid((3, 1)), "is 0, 1 or 2"),
        (identifier, Oid((0, 40)), "is 0..39"),
        (identifier, Oid((1, 2, -3)), "zero or above"),
        (relative, RelativeOid(()), "has an arc"),
        (relative, RelativeOid((-1,)), "zero or above"),
        # past what any reader takes, the first two arcs as the subidentifier that they are
        (identifier, Oid((2, 5, (1 << 128) + 1)), "at most 2^128"),
        (identifier, Oid((2, (1 << 128) - 79)), "at most 2^128"),
        (relative, RelativeOid((5, (1 << 128) + 1)), "at most 2^128"),
    ):
        assert any(words in problem for problem in admit.violations(kind, value)), value
        for rail, write in writers.items():
            said = _refused(functools.partial(write, kind, value), f"{rail} writing {value}")
            assert words in said, (rail, value, said)
    for kind, text, words in (
        (identifier, "1", "at least two components"),
        (identifier, "3.1", "is 0, 1 or 2"),
        (identifier, "1.40", "is 0..39"),
        (relative, "", ""),  # each text rail in its own words: there is no arc to read
        (identifier, f"2.5.{(1 << 128) + 1}", "at most 2^128"),
        (relative, f"{(1 << 128) + 1}", "at most 2^128"),
    ):
        for rail, read in readers.items():
            said = _refused(functools.partial(read, kind, text), f"{rail} reading {text!r}")
            assert words in said, (rail, text, said)
    for rail, read in (
        ("BER", lambda: relative.decode(decode_one(b"\x0d\x00"), strictness=Strictness.BER)),
        ("BOER", lambda: oer.decode_oer(relative, b"\x00", rules=BOER)),
        ("UPER", lambda: per.decode_per(b"\x00", relative)),
    ):
        assert "has an arc" in _refused(read, f"{rail} reading no arc")


_BITS_SRC = """T DEFINITIONS AUTOMATIC TAGS ::= BEGIN
S ::= SEQUENCE {
  f4 BIT STRING (SIZE (4)), f20 BIT STRING (SIZE (20)), f0 BIT STRING (SIZE (0)),
  v BIT STRING, c BIT STRING (SIZE (0..100)), r BIT STRING (SIZE (1..8)),
  l SEQUENCE (SIZE (0..3)) OF BIT STRING, d BIT STRING DEFAULT '101'B }
END
"""


def test_cgen_writes_a_bit_string_as_the_oracle_does_and_reads_no_other():
    """X.696 13: a fixed size is its bits padded to an octet; any other a length, the count of
    unused bits and the bits. X.691 16: the bits and never the padding, bare for a fixed size
    below 64K (unaligned at every size under UPER) and otherwise after a length counting bits.
    cgen's C holds a BIT STRING as `P_bits` (`n` in bits), writes the oracle's octets, refuses a
    value with a padding bit set as every oracle encoder does, and gives the oracle's verdict on
    damaged octets: a set padding bit, a count past seven, unused bits of an empty string, a
    size outside the constraint."""
    from bcir.asn1.cgen import COER as CGEN_COER
    from bcir.asn1.cgen import UPER as CGEN_UPER
    from bcir.asn1.values import BitString
    from bcir.tests.test_asn1_cgen import _ARENA, _schema_codec

    kind = compile_module(_BITS_SRC, "t.asn1").module.types["S"]
    full = {
        "f4": BitString(b"\xa0", 4), "f20": BitString(b"\xde\xad\xb0", 4),
        "f0": BitString(b"", 0), "v": BitString(b"\x01\x02\x03\x80", 1),
        "c": BitString(b"\xff" * 12 + b"\xf0", 4), "r": BitString(b"\x80", 7),
        "l": [BitString(b"", 0), BitString(b"\x40", 6)], "d": BitString(b"\xc0", 6),
    }  # fmt: skip
    values = [
        full,
        {**full, "d": BitString(b"\xa0", 5), "l": []},  # `d` at its default: absent
        {**full, "v": BitString(b"\x81", 4)},  # a padding bit set: no value
    ]
    run = _schema_codec(_BITS_SRC, "S", [CGEN_COER, CGEN_UPER], values)
    if run is None:
        return  # no C compiler on this host
    for index, value in enumerate(values[:2]):
        coer = oer.encode_oer(kind, value, rules=COER).hex()
        uper = per.encode_per(kind, value).hex()
        assert run([f"enc coer {index}", f"enc uper {index}"]) == [f"OK {coer}", f"OK {uper}"]
        decoded = run([f"dec coer {_ARENA} {coer}", f"dec uper {_ARENA} {uper}"])
        assert [d.split()[2] for d in decoded] == [coer, uper], decoded
    _refused(lambda: oer.encode_oer(kind, values[2], rules=COER), "the oracle, a padding bit")
    assert run(["enc coer 2", "enc uper 2"]) == ["ERR 4", "ERR 4"]
    # Damaged octets, one field at a time: each decoder's verdict is the oracle's.
    reached = set()
    for body, coer_cases, uper_cases in (
        ("BIT STRING", ["020481", "020480", "0103", "020800", "00", "0100", "03040000"], ["0100"]),
        ("BIT STRING (SIZE (4))", ["81", "80", "f0"], []),
        ("BIT STRING (SIZE (1..8))", ["0307ff80", "0300ffff", "020780", "0100"], ["e0ff", "00"]),
        ("BIT STRING (SIZE (0..100))", ["0e04" + "ff" * 12 + "f0"], ["ca", "fe"]),
    ):
        src = f"T DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nS ::= SEQUENCE {{ x {body} }}\nEND\n"
        one = compile_module(src, "t.asn1").module.types["S"]
        drive = _schema_codec(src, "S", [CGEN_COER, CGEN_UPER])
        for rule, octets in [("coer", c) for c in coer_cases] + [("uper", u) for u in uper_cases]:
            (got,) = drive([f"dec {rule} {_ARENA} {octets}"])
            try:
                if rule == "coer":
                    oer.decode_oer(one, bytes.fromhex(octets), rules=COER)
                else:
                    per.decode_per(bytes.fromhex(octets), one)
                oracle = "OK"
            except Asn1Error:
                oracle = "ERR 3"
            verdict = "OK" if got.startswith("OK") else got
            assert verdict == oracle, (body, rule, octets, got, oracle)
            if oracle == "OK":
                assert got.split()[2] == octets, (body, rule, got, octets)
            reached.add(oracle)
    assert reached == {"OK", "ERR 3"}, reached


def test_cgens_bit_string_codecs_survive_a_sanitized_campaign():
    from bcir.asn1.values import BitString

    values = [
        {"f4": BitString(b"\x50", 4), "f20": BitString(b"\x12\x34\x50", 4),
         "f0": BitString(b"", 0), "v": BitString(b"\xff" * 9 + b"\xe0", 3),
         "c": BitString(b"\x0f", 0), "r": BitString(b"\x01", 0),
         "l": [BitString(b"\x80", 7)], "d": BitString(b"\x00", 6)},
    ]  # fmt: skip
    _campaign(_BITS_SRC, "S", values, runs=200000)


def test_cgens_strings_times_and_bits_compile_warning_clean_under_every_compiler():
    """GCC's -Wextra saw what Clang's did not: a `SIZE (0)` BIT STRING emitted `P_NEED(w, 0u)`,
    a comparison `-Wtype-limits` calls always false. The IF-4e codecs compile with warnings as
    errors under every C compiler the host has, not only the one the differentials pick."""
    import shutil
    import subprocess
    import tempfile

    from bcir.asn1.cgen import COER as CGEN_COER
    from bcir.asn1.cgen import UPER as CGEN_UPER
    from bcir.asn1.cgen import generate

    compilers = sorted({c for c in (shutil.which("gcc"), shutil.which("clang")) if c})
    if not compilers:
        return  # no C compiler on this host
    with tempfile.TemporaryDirectory() as tmp:
        for index, text in enumerate((_BITS_SRC, _STR_SRC)):
            types = compile_module(text, "t.asn1").module.types
            out = generate(types, ["S"], prefix="t_", rules=[CGEN_COER, CGEN_UPER])
            with open(os.path.join(tmp, out.header_name), "w") as f:
                f.write(out.header)
            path = os.path.join(tmp, f"t{index}.c")
            with open(path, "w") as f:
                f.write(out.source)
            for cc in compilers:
                proc = subprocess.run(
                    [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic", "-fsyntax-only",
                     "-I", tmp, path],
                    capture_output=True, text=True, timeout=120,
                )  # fmt: skip
                assert proc.returncode == 0, (cc, index, proc.stderr[-1500:])


# --- IF-4f: cgen's primitive roots -----------------------------------------------------------------

_ROOTS = (
    ("INTEGER (0..1000)", [7, 1000], ["", "0000", "03e9", "ffff"]),
    ("INTEGER (5..5)", [5], ["", "00", "80", "0000"]),
    ("INTEGER", [0, -(2**63), 2**63 - 1], ["", "0180", "020001"]),
    ("BOOLEAN", [True, False], ["", "01", "7f"]),
    ("ENUMERATED { a(0), b(9) }", [9], ["", "05", "09"]),
    ("OCTET STRING (SIZE (4))", [b"\x00\x01\x02\x03"], ["", "000102", "0001020304"]),
    ("UTF8String", ["é\U0001f600"], ["", "02c080"]),
    ("OBJECT IDENTIFIER", [(1, 2, 840)], ["", "03", "032a8648", "032a8680"]),
)  # fmt: skip


def test_cgen_writes_a_primitive_root_as_the_oracle_does():
    """A primitive root (`CMSVersion ::= INTEGER`, `Digest ::= OCTET STRING`) takes a struct of
    one member, `value`, whose encoding is the primitive's own: a SEQUENCE of one mandatory
    component has no preamble (X.696 16.2, X.691 19.2). Its octets are the oracle's under COER
    and UPER -- a single-value INTEGER's UPER encoding is no bits, so one zero octet (X.691
    11.1) -- and each decoder's verdict on damaged octets is the oracle's."""
    from bcir.asn1.cgen import COER as CGEN_COER
    from bcir.asn1.cgen import UPER as CGEN_UPER
    from bcir.asn1.codec import Oid
    from bcir.tests.test_asn1_cgen import _ARENA, _schema_codec

    reached = set()
    for body, values, damaged in _ROOTS:
        src = f"T DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nR ::= {body}\nEND\n"
        kind = compile_module(src, "t.asn1").module.types["R"]
        if "OBJECT" in body:
            values = [Oid(v) for v in values]
        run = _schema_codec(src, "R", [CGEN_COER, CGEN_UPER], values)
        if run is None:
            return  # no C compiler on this host
        for index, value in enumerate(values):
            coer = oer.encode_oer(kind, value, rules=COER).hex()
            uper = per.encode_per(kind, value).hex()
            assert run([f"enc coer {index}", f"enc uper {index}"]) == [f"OK {coer}", f"OK {uper}"]
            decoded = run([f"dec coer {_ARENA} {coer or '-'}", f"dec uper {_ARENA} {uper}"])
            assert [d.split()[2] if len(d.split()) > 2 else "" for d in decoded] == [coer, uper]
        for octets in damaged:
            for rule, decode in (
                ("coer", lambda b, k=kind: oer.decode_oer(k, b, rules=COER)),
                ("uper", lambda b, k=kind: per.decode_per(b, k)),
            ):
                (got,) = run([f"dec {rule} {_ARENA} {octets or '-'}"])
                try:
                    decode(bytes.fromhex(octets))
                    oracle = "OK"
                except Asn1Error:
                    oracle = "ERR"
                assert ("OK" if got.startswith("OK") else "ERR") == oracle, (
                    body,
                    rule,
                    octets,
                    got,
                )
                reached.add(oracle)
    assert reached == {"OK", "ERR"}, reached


_HELD_SRC = """T DEFINITIONS AUTOMATIC TAGS ::= BEGIN
R ::= INTEGER (10..20)
W ::= INTEGER (0..1000)
N ::= INTEGER (-5..5)
X ::= INTEGER (0..1000, ...)
E ::= ENUMERATED { a(0), b(1), c(2) }
F ::= ENUMERATED { a(0), b(1), ..., c(2) }
S ::= SEQUENCE { r R, n N, e E, x X, f F }
END
"""


def test_oer_holds_an_integer_and_an_enumerated_to_the_constraint_that_shapes_it():
    """X.696 10 and 11: an INTEGER's effective constraint picks its OER form, and an ENUMERATED
    names one of its enumerators. OER's encoder wrote 21 as `INTEGER (10..20)` and 3 as a
    three-item ENUMERATED, and its decoders read them back (and 1001 as `INTEGER (0..1000)`),
    where PER refuses all of them and cgen's C refused the octets -- a primitive-root witness
    found it. The plan rail and its C twin wrote the same octets. One rule for every OER rail
    now (oer.py's `_value_violation`, emit.py's and bcir_emit.c's `oer_hold`); an extensible
    constraint still reads and writes what lies past its root. The C twin's PER path also read
    -2^64 as 0, so `INTEGER (-5..5)` wrote the offset of 0 for it."""
    import tempfile

    from bcir.asn1.emit import EmitRules, emit, flatten
    from bcir.asn1.encode_plan import compile_encode_plan
    from bcir.tests.test_asn1_cgen import _CC
    from bcir.tests.test_c_emit import _build, _drive

    types = compile_module(_HELD_SRC, "t.asn1").module.types
    outside = [("R", 21, "15"), ("R", 9, "09"), ("W", 1001, "03e9"), ("N", 6, "06"),
               ("N", -6, "fa"), ("E", 3, "03")]  # fmt: skip
    for name, value, octets in outside:
        for rules in (COER, BOER):
            _refused(lambda n=name, v=value, r=rules: oer.encode_oer(types[n], v, rules=r), name)
            _refused(
                lambda n=name, o=octets, r=rules: oer.decode_oer(
                    types[n], bytes.fromhex(o), rules=r
                ),
                f"{name} reading {octets}",
            )
        _refused(lambda n=name, v=value: per.encode_per(types[n], v), f"PER {name} {value}")
    assert oer.decode_oer(types["X"], bytes.fromhex("0203e9"), rules=COER) == 1001
    assert oer.decode_oer(types["F"], bytes.fromhex("05"), rules=COER) == 5
    kind = types["S"]
    plan = compile_encode_plan(kind, module="t", type_name="S")
    good = {"r": 20, "n": -5, "e": 2, "x": 1001, "f": 7}
    bad = [{**good, "r": 21}, {**good, "n": -6}, {**good, "e": 3}]
    for value in bad:
        _refused(lambda v=value: emit(plan, flatten(plan, v), rules=EmitRules.COER), str(value))
    assert emit(plan, flatten(plan, good), rules=EmitRules.COER) == oer.encode_oer(
        kind, good, rules=COER
    )
    if _CC is None:
        return
    # PER's control: every field inside its root, so only `n` differs between the two lines.
    inside = {"r": 20, "n": -5, "e": 2, "x": 5, "f": 1}
    wide = {**inside, "n": -(2**64)}
    lines = ["plan " + plan.serialize().hex()]
    lines += [f"emit coer {flatten(plan, v).hex()}" for v in [good, *bad]]
    lines += [f"emit cper-u {flatten(plan, v).hex()}" for v in (inside, wide)]
    with tempfile.TemporaryDirectory() as tmp:
        replies = [r for r in _drive(_build(tmp), lines) if r != "ok"]
    assert replies[0] == "ok " + oer.encode_oer(kind, good, rules=COER).hex(), replies[0]
    assert all(r.startswith("err") for r in replies[1 : 1 + len(bad)]), replies
    assert replies[-2] == "ok " + per.encode_per(kind, inside).hex(), replies[-2]
    assert replies[-1].startswith("err"), replies[-1]  # -2^64 is not 0
    _refused(
        lambda: emit(plan, flatten(plan, wide), rules=EmitRules.CANONICAL_PER_UNALIGNED), "-2^64"
    )


_SIZED_SRC = """T DEFINITIONS AUTOMATIC TAGS ::= BEGIN
S ::= SEQUENCE {
  o OCTET STRING (SIZE (2..4)), f OCTET STRING (SIZE (3)), m OCTET STRING (SIZE (1..MAX)),
  i IA5String (SIZE (2..4)), n NumericString (SIZE (2)),
  x OCTET STRING (SIZE (2..4, ...)), u UTF8String (SIZE (2..4)), l SEQUENCE (SIZE (2..4)) OF NULL }
END
"""


def test_oer_holds_a_string_to_the_sizes_that_shape_it():
    """X.696 8.2.8, 14 and 27: the plan rail and its C twin wrote a string outside of the range of sizes that OER sees,
    which `oer.encode_oer` did too, but for a SIZE of one number. What OER does not see they still write: a SIZE with a
    marker, one of a UTF8String, and one of a list (8.2.1 c, 8.2.2 g and h)."""
    import tempfile

    from bcir.asn1.emit import EmitRules, emit, flatten
    from bcir.asn1.encode_plan import compile_encode_plan
    from bcir.tests.test_asn1_cgen import _CC
    from bcir.tests.test_c_emit import _build, _drive

    kind = compile_module(_SIZED_SRC, "t.asn1").module.types["S"]
    plan = compile_encode_plan(kind, module="t", type_name="S")
    within = {
        "o": b"KL",
        "f": b"KLM",
        "m": b"K",
        "i": "KLMN",
        "n": "12",
        "x": b"KL",
        "u": "KL",
        "l": [NULL] * 2,
    }
    good = [within, within | {"x": b"KLMNO", "u": "K", "l": [NULL]}]
    bad = [within | one for one in (
        {"o": b"K"}, {"o": b"KLMNO"}, {"f": b"KL"}, {"f": b"KLMN"}, {"m": b""},
        {"i": "K"}, {"i": "KLMNO"}, {"n": "1"}, {"n": "123"},
    )]  # fmt: skip
    for value in good:
        wrote = emit(plan, flatten(plan, value), rules=EmitRules.COER)
        assert wrote == oer.encode_oer(kind, value, rules=COER), value
    for value in bad:
        _refused(lambda v=value: oer.encode_oer(kind, v, rules=COER), str(value))
        _refused(lambda v=value: emit(plan, flatten(plan, v), rules=EmitRules.COER), str(value))
    if _CC is None:
        return
    lines = ["plan " + plan.serialize().hex()]
    lines += [f"emit coer {flatten(plan, v).hex()}" for v in (*good, *bad)]
    with tempfile.TemporaryDirectory() as tmp:
        replies = [r for r in _drive(_build(tmp), lines) if r != "ok"]
    assert replies[:2] == ["ok " + oer.encode_oer(kind, v, rules=COER).hex() for v in good], replies
    assert len(replies) == 2 + len(bad) and all(r.startswith("err") for r in replies[2:]), replies


# --- IF-4f: cgen's extension additions and alternatives ----------------------------------------------

_EXT_SRC = """T DEFINITIONS AUTOMATIC TAGS ::= BEGIN
E ::= SEQUENCE { a INTEGER (0..255), ..., b BOOLEAN, c OCTET STRING OPTIONAL,
  [[ d INTEGER (0..7), e UTF8String OPTIONAL, f INTEGER (0..9) DEFAULT 4 ]],
  g INTEGER (0..100) DEFAULT 7, ..., z BOOLEAN }
E2 ::= SEQUENCE { q BOOLEAN }
C ::= CHOICE { x INTEGER (0..7), y BOOLEAN, ..., w OCTET STRING, v E2 }
S ::= SEQUENCE { e E, c C, l SEQUENCE (SIZE (0..2)) OF C }
END
"""
_EXT_ES = (
    {"a": 1, "z": True}, {"a": 1, "b": True, "z": False},
    {"a": 1, "b": True, "c": b"xy", "d": 3, "e": "é", "f": 4, "g": 7, "z": True},
    {"a": 1, "b": False, "d": 5, "z": True},
    {"a": 2, "b": True, "g": 99, "f": 9, "d": 0, "z": True},
)  # fmt: skip
_EXT_CS = (("x", 3), ("w", b"ab"), ("v", {"q": True}), ("y", False))

#: G's damaged octets, (rule, hex): G ::= SEQUENCE { a BOOLEAN, ..., b INTEGER (0..7) DEFAULT 2,
#: [[ p INTEGER (0..7) OPTIONAL, q INTEGER (0..7) DEFAULT 1 ]] }; H a CHOICE with additions.
_EXT_DAMAGE = (
    ("G", "coer", "00ff"), ("G", "coer", "80ff020600"), ("G", "coer", "80ff0206800102"),
    ("G", "coer", "80ff0206400100"), ("G", "coer", "80ff0205200105"),
    ("G", "coer", "80ff020680020300"), ("G", "coer", "80ff0206810103"),
    ("G", "coer", "80ff0208800103"), ("G", "coer", "80ff0206800103"),
    ("G", "uper", "c080"), ("G", "uper", "c0c02c00"),
    ("H", "coer", "8201ff"), ("H", "coer", "820101"), ("H", "coer", "82020100"),
    ("H", "coer", "8501ff"), ("H", "uper", "8101a0"), ("H", "uper", "800180"),
    ("H", "uper", "820100"), ("H", "uper", "c040406800"), ("H", "uper", "8101a1"),
    ("G", "uper", "e0500b00"),
)  # fmt: skip
_EXT_DAMAGE_SRC = """T DEFINITIONS AUTOMATIC TAGS ::= BEGIN
G ::= SEQUENCE { a BOOLEAN, ..., b INTEGER (0..7) DEFAULT 2,
  [[ p INTEGER (0..7) OPTIONAL, q INTEGER (0..7) DEFAULT 1 ]] }
H ::= CHOICE { x BOOLEAN, ..., y BOOLEAN, z INTEGER (0..7) }
END
"""


def test_cgen_writes_extension_additions_and_alternatives_as_the_oracle_does():
    """X.696 16.4-16.5 and X.691 19.7-19.9: after a SEQUENCE's root, a presence bitmap of one
    bit per addition the type has, then each present addition as an open type -- a version
    bracket one addition, encoded as the SEQUENCE of its members, which sit flat in the
    struct. X.696 20.2 and X.691 23.8: an extension alternative's value is an open type after
    its tag, or after the extension bit and a normally small index. cgen's C writes the
    oracle's octets, and its decoders give the oracle's verdicts: an addition a newer version
    added is skipped, and an alternative that one added, which the oracle has as it came, has a
    status here and no value; a set extension bit over a bitmap naming none, a DEFAULT addition present
    and equal, a bracket with every member absent or at its default, octets after an open
    type's value, a bitmap's set unused bits and a long index a short one spells are refused.
    The PER oracle read the empty bitmap, where CANONICAL-OER refused it."""
    from bcir.asn1.cgen import COER as CGEN_COER
    from bcir.asn1.cgen import UPER as CGEN_UPER
    from bcir.tests.asn1_c_codecs import has_later
    from bcir.tests.test_asn1_cgen import _ARENA, _schema_codec

    kind = compile_module(_EXT_SRC, "t.asn1").module.types["S"]
    values = [
        {"e": e, "c": _EXT_CS[i % 4], "l": [_EXT_CS[(i + 1) % 4]]} for i, e in enumerate(_EXT_ES)
    ]
    run = _schema_codec(_EXT_SRC, "S", [CGEN_COER, CGEN_UPER], values)
    if run is None:
        return  # no C compiler on this host
    for index, value in enumerate(values):
        coer = oer.encode_oer(kind, value, rules=COER).hex()
        uper = per.encode_per(kind, value).hex()
        assert run([f"enc coer {index}", f"enc uper {index}"]) == [f"OK {coer}", f"OK {uper}"]
        decoded = run([f"dec coer {_ARENA} {coer}", f"dec uper {_ARENA} {uper}"])
        assert [d.split()[2] for d in decoded] == [coer, uper], decoded
    types = compile_module(_EXT_DAMAGE_SRC, "t.asn1").module.types
    drives = {name: _schema_codec(_EXT_DAMAGE_SRC, name, [CGEN_COER, CGEN_UPER]) for name in "GH"}
    reached = set()
    for name, rule, octets in _EXT_DAMAGE:
        (got,) = drives[name]([f"dec {rule} {_ARENA} {octets}"])
        try:
            if rule == "coer":
                value = oer.decode_oer(types[name], bytes.fromhex(octets), rules=COER)
            else:
                value = per.decode_per(bytes.fromhex(octets), types[name])
            oracle = "ERR 5" if has_later(value) else "OK"
        except Asn1Error:
            oracle = "ERR"
        verdict = got if got == "ERR 5" else got.split()[0]
        assert verdict == oracle, (name, rule, octets, got)
        reached.add((oracle, rule))
    assert reached == {(o, rule) for o in ("OK", "ERR", "ERR 5") for rule in ("coer", "uper")}
    # The PER oracle's own half: the empty bitmap BASIC-PER reads and CANONICAL-PER refuses.
    _refused(lambda: per.decode_per(bytes.fromhex("c080"), types["G"]), "an empty bitmap")


def test_cgens_extension_codecs_survive_a_sanitized_campaign():
    values = [
        {"e": _EXT_ES[2], "c": ("v", {"q": False}), "l": [("w", b"x" * 30), ("x", 7)]},
    ]
    _campaign(_EXT_SRC, "S", values, runs=200000, tolerant=True)


# --- IF-4f: cgen's fragmented lengths -------------------------------------------------------------

_FRAG_SRC = """T DEFINITIONS AUTOMATIC TAGS ::= BEGIN
S ::= SEQUENCE { o OCTET STRING, b BIT STRING, w OCTET STRING (SIZE (0..100000)), ...,
  x OCTET STRING }
END
"""
_FRAG_DRIVER = r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "t_codec.h"
@DECLS@
static const t_S *const VALUES[] = {@REFS@};
static _Alignas(64) uint8_t arena_mem[1 << 23];
static uint8_t in[1 << 21], out[1 << 21], again[1 << 21];
static void hex(const uint8_t *p, size_t n) {
  size_t i;
  for (i = 0; i < n; i++) printf("%02x", p[i]);
  putchar(10);
}
int main(int argc, char **argv) {
  size_t i, len, n;
  int st;
  for (i = 0; i < sizeof VALUES / sizeof VALUES[0]; i++) {
    st = t_uper_encode_S(VALUES[i], out, sizeof out, &len);
    if (st) printf("ERR %d\n", st); else hex(out, len);
  }
  for (i = 1; i < (size_t)argc; i++) {  /* each file: decoded, then re-encoded */
    FILE *f = fopen(argv[i], "rb");
    t_S v;
    t_arena a;
    if (!f) return 2;
    n = fread(in, 1, sizeof in, f);
    fclose(f);
    a.base = arena_mem; a.cap = sizeof arena_mem; a.used = 0;
    st = t_uper_decode_S(in, n, &v, &a);
    if (st) { printf("ERR %d\n", st); continue; }
    st = t_uper_encode_S(&v, again, sizeof again, &len);
    printf("%s\n", st == 0 && len == n && memcmp(again, in, n) == 0 ? "SAME" : "DIFF");
  }
  return 0;
}
"""


def test_cgen_fragments_a_length_past_16k_as_the_oracle_does():
    """X.691 11.9.3.8: a count of 16K units or more goes in fragments -- 64K, 48K, 32K or 16K
    units after the octet `C4`..`C1`, as many blocks as are left, up to four -- and then the rest
    after an ordinary length, zero when none is left. cgen's UPER refused every such length
    (`P_E_LIMIT`); it writes the oracle's octets now, for an OCTET STRING, a BIT STRING (16K
    bits a block), a SIZE past 64K and an extension addition's open type, and reads them back
    into one run of the arena. A fragment after one of fewer than four blocks is the second
    spelling of a count, which the oracle read and both decoders refuse now."""
    import subprocess
    import tempfile

    from bcir.asn1.cgen import UPER as CGEN_UPER
    from bcir.asn1.cgen import CModel, ValueWriter, generate
    from bcir.asn1.values import BitString
    from bcir.tests.test_asn1_cgen import _CC

    types = compile_module(_FRAG_SRC, "t.asn1").module.types
    kind = types["S"]
    sizes = (0, 127, 128, 16383, 16384, 16385, 32768, 49152, 65536, 65537, 147456)
    values = []
    for i, n in enumerate(sizes):
        data = bytes((j * 7 + i) & 0xFF for j in range(n))
        bits = n * 3 // 2 + 1
        raw = bytes((j * 13 + 1) & 0xFF for j in range((bits + 7) // 8))
        unused = -bits % 8
        if unused:
            raw = raw[:-1] + bytes([raw[-1] & (0xFF << unused) & 0xFF])
        value = {"o": data, "b": BitString(raw, unused), "w": data[: min(n, 100000)]}
        if i % 2:
            value["x"] = data[: n // 3]
        values.append(value)
    want = [per.encode_per(kind, v) for v in values]
    # Two 16K fragments where one 32K block is the spelling, bit for bit as UPER lays it out
    # (the length follows the extension bit, unaligned): the only fault in it is the second
    # fragment, which the oracle reads with that rule taken away.
    bits = per.BitWriter(U)
    bits.put_bit(0)  # no addition
    for _ in range(2):
        bits.put_bits(0xC1, 8)
        bits.put_octets(bytes(16384))
    bits.put_bits(0, 8)  # o's final length
    bits.put_bits(0, 8)  # b: no bits
    bits.put_bits(0, 8)  # w: no octets
    second = bits.to_bytes()
    message = _refused(lambda: per.decode_per(second, kind), "two 16K fragments")
    assert "11.9.3.8.1" in message, message
    if _CC is None:
        return
    source = generate(types, ["S"], prefix="t_", rules=[CGEN_UPER])
    model = CModel(types, ["S"], "t_")
    writer = ValueWriter(model)
    decls = ""
    for i, value in enumerate(values):
        decls = writer.define(f"t_value{i}", "S", value)
    driver = _FRAG_DRIVER.replace("@DECLS@", decls).replace(
        "@REFS@", ", ".join(f"&t_value{i}" for i in range(len(values)))
    )
    with tempfile.TemporaryDirectory() as tmp:
        for name, text in (("t_codec.h", source.header), ("t_codec.c", source.source),
                           ("main.c", driver)):  # fmt: skip
            with open(os.path.join(tmp, name), "w") as fh:
                fh.write(text)
        files = []
        for i, octets in enumerate([*want, second]):
            files.append(os.path.join(tmp, f"in{i}.bin"))
            with open(files[-1], "wb") as fh:
                fh.write(octets)
        binary = os.path.join(tmp, "frag")
        built = subprocess.run(
            [_CC, "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", "-I", tmp,
             os.path.join(tmp, "main.c"), os.path.join(tmp, "t_codec.c"), "-o", binary],
            capture_output=True, text=True, timeout=600,
        )  # fmt: skip
        assert built.returncode == 0, built.stderr[-2000:]
        lines = subprocess.run(
            [binary, *files], capture_output=True, text=True, timeout=600
        ).stdout.splitlines()
    encoded, decoded = lines[: len(values)], lines[len(values) :]
    for n, got, octets in zip(sizes, encoded, want):
        assert got == octets.hex(), (n, got[:40], octets.hex()[:40])
    assert decoded == ["SAME"] * len(values) + ["ERR 3"], decoded


_WIDE_SRC = """T DEFINITIONS AUTOMATIC TAGS ::= BEGIN
W ::= ENUMERATED { neg(-200), small(5), big(300), huge(70000) }
X ::= ENUMERATED { a(0), b(1), ... }
S ::= SEQUENCE { w W, x X, l SEQUENCE (SIZE (0..3)) OF W }
END
"""


def test_cgen_writes_an_enumerator_past_127_in_the_long_form():
    """X.696 11.3-11.4: an enumerator's number, one octet for 0..127, else a count octet with its
    top bit set and the number SIGNED in the fewest octets. cgen refused any enumerator outside
    0..127; it carries one in `int64_t` now, writes the oracle's octets under COER and UPER (whose
    index needs no long form), and reads as CANONICAL-OER reads: a long form for 0..127 or in
    more octets than the number needs is refused, and an extensible type's number a newer version
    added is carried."""
    from bcir.asn1.cgen import COER as CGEN_COER
    from bcir.asn1.cgen import UPER as CGEN_UPER
    from bcir.tests.test_asn1_cgen import _ARENA, _schema_codec

    types = compile_module(_WIDE_SRC, "t.asn1").module.types
    values = [{"w": -200, "x": 0, "l": [300, 70000, 5]}, {"w": 5, "x": 1, "l": []},
              {"w": 70000, "x": 0, "l": [-200]}]  # fmt: skip
    run = _schema_codec(_WIDE_SRC, "S", [CGEN_COER, CGEN_UPER], values)
    if run is None:
        return  # no C compiler on this host
    for index, value in enumerate(values):
        coer = oer.encode_oer(types["S"], value, rules=COER).hex()
        uper = per.encode_per(types["S"], value).hex()
        assert run([f"enc coer {index}", f"enc uper {index}"]) == [f"OK {coer}", f"OK {uper}"]
        decoded = run([f"dec coer {_ARENA} {coer}", f"dec uper {_ARENA} {uper}"])
        assert [d.split()[2] for d in decoded] == [coer, uper], decoded
    reached = set()
    for name, octets in (("W", "05"), ("W", "8105"), ("W", "82012c"), ("W", "8300012c"),
                         ("W", "82ff38"), ("W", "06"), ("X", "00"), ("X", "7f"),
                         ("X", "82012c"), ("X", "8105")):  # fmt: skip
        (got,) = _schema_codec(_WIDE_SRC, name, [CGEN_COER, CGEN_UPER])(
            [f"dec coer {_ARENA} {octets}"]
        )
        try:
            oer.decode_oer(types[name], bytes.fromhex(octets), rules=COER)
            oracle = "OK"
        except Asn1Error:
            oracle = "ERR"
        assert ("OK" if got.startswith("OK") else "ERR") == oracle, (name, octets, got)
        reached.add(oracle)
    assert reached == {"OK", "ERR"}


# --- IF-4g: open types resolved through their table on every rule -----------------------------------

_TABLE_SRC = """T DEFINITIONS AUTOMATIC TAGS ::= BEGIN
ALG ::= CLASS { &id OBJECT IDENTIFIER UNIQUE, &Type OPTIONAL } WITH SYNTAX { ID &id [TYPE &Type] }
P ::= SEQUENCE { n INTEGER (0..7), f BOOLEAN }
Algs ALG ::= { { ID { 1 2 3 } TYPE P } | { ID { 1 2 4 } TYPE INTEGER (0..1000) }, ... }
AI ::= SEQUENCE { algorithm ALG.&id({Algs}), parameters ALG.&Type({Algs}{@algorithm}) OPTIONAL }
S ::= SEQUENCE { a AI, ..., b AI }
END
"""


def test_an_open_type_is_its_contained_value_under_each_rules_own_encoding():
    """X.691 11.2 and X.696 30: an open type holds the contained value's encoding under the SAME
    rules. PER and OER carried whatever octets they were handed -- DER's, from a DER decode --
    and resolved nothing; JER and XER read the octets as BER. A `Contained` value is the
    contained abstract value now: every rule resolves its type through the table (X.682 10.19)
    and writes it with its own rules, a value no row names is refused by name on every rule,
    PER and OER decoders resolve the octets under their own rules beside them
    (`<name>.resolved`), and `as_contained` turns one rule's decode into a value any rule
    writes -- DER to PER, octet for octet what PER writes from the abstract value."""
    from bcir.asn1 import admit, jer, xer
    from bcir.asn1.codec import Oid, encode_tlv
    from bcir.asn1.schema import DER, Contained, as_contained, selected_type

    types = compile_module(_TABLE_SRC, "t.asn1").module.types
    kind, ai = types["S"], types["AI"]
    params = ai.components[1]
    p_type = selected_type(params, {"algorithm": Oid((1, 2, 3))})
    i_type = selected_type(params, {"algorithm": Oid((1, 2, 4))})
    inner = {"n": 5, "f": True}
    value = {
        "a": {"algorithm": Oid((1, 2, 3)), "parameters": Contained(inner)},
        "b": {"algorithm": Oid((1, 2, 4)), "parameters": Contained(700)},
    }

    def octets(encode):
        return {
            "a": {"algorithm": Oid((1, 2, 3)), "parameters": encode(p_type, inner)},
            "b": {"algorithm": Oid((1, 2, 4)), "parameters": encode(i_type, 700)},
        }

    der_inner = lambda k, v: encode_tlv(k.encode(v))  # noqa: E731
    rules = {
        "DER": (lambda v: encode_tlv(kind.encode(v)), der_inner),
        "UPER": (lambda v: per.encode_per(kind, v), per.encode_per),
        "APER": (
            lambda v: per.encode_per(kind, v, variant=A),
            lambda k, v: per.encode_per(k, v, variant=A),
        ),
        "COER": (
            lambda v: oer.encode_oer(kind, v, rules=COER),
            lambda k, v: oer.encode_oer(k, v, rules=COER),
        ),
    }
    written = {}
    for rule, (encode, encode_inner) in rules.items():
        written[rule] = encode(value)
        assert written[rule] == encode(octets(encode_inner)), rule  # the rule's own octets inside
    assert written["UPER"] != per.encode_per(kind, octets(der_inner))  # not DER's inside PER
    # JER and XER write the contained value itself, as from its BER octets.
    assert jer.encode_jer(kind, value) == jer.encode_jer(kind, octets(der_inner))
    assert xer.encode_xer(kind, value) == xer.encode_xer(kind, octets(der_inner))
    # PER and OER resolve under their own rules; a decode of any rule transcodes through it.
    CANONICAL = per.PerRules.CANONICAL
    for rule, decode, carrier in (
        (
            "UPER",
            lambda b: per.decode_per(b, kind),
            per.carrier(per.PerVariant.UNALIGNED, CANONICAL),
        ),
        ("APER", lambda b: per.decode_per(b, kind, variant=A), per.carrier(A, CANONICAL)),
        ("COER", lambda b: oer.decode_oer(kind, b, rules=COER), oer.carrier(COER)),
        ("DER", lambda b: kind.decode(decode_one(b), strictness=Strictness.DER), DER),
    ):
        decoded = decode(written[rule])
        assert decoded["a"]["parameters.resolved"] == inner, rule
        assert decoded["b"]["parameters.resolved"] == 700, rule
        assert admit.violations(kind, decoded, carrier) == [], rule
        portable = as_contained(kind, decoded, carrier)
        assert portable == value, (rule, portable)
        assert per.encode_per(kind, portable) == written["UPER"], rule
    # Octets after the contained value's own: the open type stays unresolved, its octets kept.
    damaged = octets(lambda k, v: oer.encode_oer(k, v, rules=COER) + b"\x00")
    decoded = oer.decode_oer(kind, oer.encode_oer(kind, damaged, rules=COER), rules=COER)
    assert "parameters.resolved" not in decoded["a"], decoded
    # A row no table names is refused on every rule, and by the checker.
    unknown = {"a": {"algorithm": Oid((1, 2, 99)), "parameters": Contained(inner)}}
    for rule, (encode, _inner) in rules.items():
        _refused(lambda e=encode: e(unknown), f"{rule}: no row")
    _refused(lambda: jer.encode_jer(kind, unknown), "JER: no row")
    _refused(lambda: xer.encode_xer(kind, unknown), "XER: no row")
    assert admit.admits(kind, value)
    assert not admit.admits(kind, unknown)
    assert not admit.admits(
        kind, {"a": {"algorithm": Oid((1, 2, 3)), "parameters": Contained({"n": 9, "f": True})}}
    )
