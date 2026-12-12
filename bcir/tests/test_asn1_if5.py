"""IF-5: the backend's rules (docs/BCIR_INTERFACE_PHASE_ROADMAP.md, IF-5).

IF-5a, aligned PER. cgen built COER and UNALIGNED PER; CANONICAL-PER ALIGNED is UPER's fields
octet-aligned where X.691 11.1.4 says -- before an unconstrained or semi-constrained number, a
length, an octet string past two octets, a BIT STRING past 16 bits, a string past 16 bits --
with 11.5.7's constrained whole numbers (a bit-field below 256 values, one aligned octet at 256,
two up to 64K, a length and aligned octets past that) and 30.5.2's character widths rounded to a
power of two. cgen's APER is UPER's emitters with those differences (`self.aligned`), held to
the oracle's ALIGNED variant over IF-3's generated values for every corpus type
(`test_asn1_random_values`), over the vectors below, and on damaged input: a set pad bit before
an aligned field and 11.5.7.4's offset in more octets than it needs are refused, as the oracle
refuses them.

`tools/testing/faults/if5.json` breaks each rule.
"""

from __future__ import annotations

from bcir.asn1 import oer, per
from bcir.asn1.codec import Asn1Error, Oid
from bcir.asn1.values import BitString
from bcir.frontends.asn1 import compile_module

A = per.PerVariant.ALIGNED
COER = oer.OerRules.CANONICAL

_APER_SRC = """T DEFINITIONS AUTOMATIC TAGS ::= BEGIN
S ::= SEQUENCE {
  a INTEGER (0..7), b INTEGER (0..255), c INTEGER (0..256), d INTEGER (0..65535),
  e INTEGER (0..100000), f INTEGER (5..MAX), g INTEGER, h BOOLEAN,
  i OCTET STRING (SIZE (2)), j OCTET STRING (SIZE (3)), k OCTET STRING (SIZE (0..10)),
  l OCTET STRING, m BIT STRING (SIZE (12)), n BIT STRING (SIZE (20)), o BIT STRING,
  p IA5String, q IA5String (SIZE (2)), r NumericString (SIZE (5)), s UTF8String,
  t SEQUENCE (SIZE (0..300)) OF BOOLEAN, u UTCTime, v ENUMERATED { x, y, z },
  w CHOICE { p1 BOOLEAN, p2 INTEGER (0..3) }, x OBJECT IDENTIFIER, ..., y INTEGER (0..1000) }
G ::= SEQUENCE { a INTEGER (0..7), b INTEGER (0..255) }
H ::= INTEGER (0..100000)
Q ::= SEQUENCE { a BOOLEAN, b IA5String (SIZE (3)), c BOOLEAN, d NumericString (SIZE (1..10)),
  e BOOLEAN, f IA5String (SIZE (2)) }
END
"""
_BASE = {
    "a": 5, "b": 200, "c": 256, "d": 40000, "e": 99999, "f": 70000, "g": -129, "h": True,
    "i": b"ab", "j": b"xyz", "k": b"12345", "l": b"hello", "m": BitString(b"\xab\xc0", 4),
    "n": BitString(b"\xab\xcd\xe0", 4), "o": BitString(b"\x80", 7), "p": "hi", "q": "ok",
    "r": "12 34", "s": "été", "t": [True, False, True], "u": "991231235959Z", "v": 2,
    "w": ("p2", 3), "x": Oid((1, 2, 840)),
}  # fmt: skip
_VALUES = [
    _BASE,
    {**_BASE, "y": 777, "l": b"", "k": b"", "o": BitString(b"", 0), "t": [], "e": 0, "c": 0,
     "f": 5},
]  # fmt: skip

#: (root, APER octets): G's `b` after three bits and five pad bits, H's 11.5.7.4 long form --
#: each a valid encoding, a set pad bit, or more offset octets than the value needs.
_DAMAGE = (
    ("G", "a0c8"), ("G", "a1c8"), ("G", "a4c8"),
    ("H", "40012c"), ("H", "8000012c"), ("H", "41012c"),
)  # fmt: skip


def test_cgen_writes_aligned_per_as_the_oracle_does():
    """Every alignment X.691 11.1.4 places, every 11.5.7 case (`c`'s 257 values take two aligned
    octets, `d`'s 64K two, `e`'s 100001 a length and the offset's octets), 30.5.2's widths
    (IA5String's 7 bits are 8), times as 8-bit VisibleString, and an addition's open type:
    cgen's APER writes the oracle's octets and reads them back; its decoders give the oracle's
    verdicts on a set pad bit and on a long offset."""
    from bcir.asn1.cgen import APER, COER as CGEN_COER, UPER  # noqa: N811
    from bcir.tests.test_asn1_cgen import _ARENA, _schema_codec

    types = compile_module(_APER_SRC, "t.asn1").module.types
    run = _schema_codec(_APER_SRC, "S", [CGEN_COER, UPER, APER], _VALUES)
    if run is None:
        return  # no C compiler on this host
    for index, value in enumerate(_VALUES):
        want = per.encode_per(types["S"], value, variant=A).hex()
        assert run([f"enc aper {index}"]) == [f"OK {want}"], index
        (got,) = run([f"dec aper {_ARENA} {want}"])
        assert got.split()[2] == want, got
        assert want != per.encode_per(types["S"], value).hex()  # not UPER's octets
    # Strings after odd bit fields, where an alignment shows: 3 x 8 and 10 x 4 bits pass 16
    # (30.5.7), 2 x 8 does not and stays where the BOOLEAN left it.
    q_values = [{"a": True, "b": "abc", "c": False, "d": "0 9", "e": True, "f": "hi"}]
    q_run = _schema_codec(_APER_SRC, "Q", [APER], q_values)
    want = per.encode_per(types["Q"], q_values[0], variant=A).hex()
    assert q_run(["enc aper 0"]) == [f"OK {want}"], want
    assert q_run([f"dec aper {_ARENA} {want}"])[0].split()[2] == want
    reached = set()
    for root, octets in _DAMAGE:
        (got,) = _schema_codec(_APER_SRC, root, [APER])([f"dec aper {_ARENA} {octets}"])
        try:
            per.decode_per(bytes.fromhex(octets), types[root], variant=A)
            oracle = "OK"
        except Asn1Error:
            oracle = "ERR"
        assert ("OK" if got.startswith("OK") else "ERR") == oracle, (root, octets, got)
        reached.add(oracle)
    assert reached == {"OK", "ERR"}


def test_cgens_aper_codecs_survive_a_sanitized_campaign():
    from bcir.tests.test_asn1_if4 import _campaign

    _campaign(_APER_SRC, "S", list(_VALUES), runs=200000, tolerant=True, aper=True)
