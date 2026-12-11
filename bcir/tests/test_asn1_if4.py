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

from bcir.asn1 import oer, per
from bcir.asn1.codec import Asn1Error, RelativeOid, Strictness, from_tlv
from bcir.asn1.generate import random_value
from bcir.asn1.tlv import decode_one
from bcir.asn1.values import BitString, decode_real, encode_real
from bcir.frontends.asn1 import compile_module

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
    except Asn1Error as exc:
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
    # X.696 §13.1: a fixed size is the bits padded to an octet, no length, no unused-bit octet
    ("B12", BitString(b"\xab\xc0", 4), "abc0", "abc0", "abc0"),
    # X.696 §13.2: a length, the unused-bit count, the bits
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
    """`9912312359Z` is a UTCTime X.680 §47.3 admits (no seconds), and one DER does not: the
    canonical rules refuse to write or read it, the basic rules carry it."""
    kind = _types()["UT"]
    loose = "9912312359Z"
    assert "11.8" in _refused(lambda: per.encode_per(kind, loose), "CANONICAL-PER, no seconds")
    assert "11.8" in _refused(
        lambda: oer.encode_oer(kind, loose, rules=COER), "CANONICAL-OER, no seconds"
    )
    basic_per = per.encode_per(kind, loose, rules=per.PerRules.BASIC)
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


def test_a_real_no_binary64_holds_is_refused_not_rounded_and_never_a_traceback():
    """This model carries a REAL as a binary64. BER admits values past it: one is refused by
    name, where it raised OverflowError (exponent 2000) or read as -0.0 (2^-1078)."""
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
    for text in ("1.E400", "1.E-400"):
        field = bytes([0x03]) + text.encode()
        assert "binary64" in _refused(lambda f=field: decode_real(f), f"decimal {text}")
    assert decode_real(bytes([0x03]) + b"0.E-400") == 0.0  # zero is zero at any exponent
    assert decode_real(bytes.fromhex("c1fbce01")) == -(2.0**-1074)  # the smallest subnormal
    assert "binary64" in _refused(lambda: decode_real(bytes.fromhex("c1fbcd01")), "-2^-1075")


def _extended_spelling(name: str, value, variant) -> bytes:
    """The extension bit set, then the unconstrained form of `value` (X.691 §13.1 and the SIZE
    clauses' "as if there was no effective size constraint"): what an encoder writes for a value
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


def test_canonical_oer_writes_a_bit_strings_padding_as_zero_and_reads_no_other():
    """X.696 §13: the bits after the last are zero. CANONICAL-OER refuses a set one -- one value,
    one spelling -- and BASIC-OER reads the value, its padding cleared."""
    types = _types()
    for name, octets, bits in (("B4", "24", "20"), ("B", "0205a7", "0205a0")):
        kind = types[name]
        assert "13" in _refused(
            lambda k=kind, o=octets: oer.decode_oer(k, bytes.fromhex(o), rules=COER),
            f"{name}: a padding bit set",
        )
        value = oer.decode_oer(kind, bytes.fromhex(octets), rules=BOER)
        assert oer.encode_oer(kind, value, rules=COER).hex() == bits, (name, value)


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
