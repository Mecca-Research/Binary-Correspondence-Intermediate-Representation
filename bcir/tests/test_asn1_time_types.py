"""DATE, TIME-OF-DAY, DATE-TIME, DURATION, OID-IRI and RELATIVE-OID-IRI on every rail, and what the
canonical rules make of every text of a GeneralizedTime, a UTCTime and a DURATION.

X.690 8.21, 8.22 and 8.26, X.691 26, 27 and 32 and X.696 23, 24 and 29 (02/2021) encode them, and the
octets below are worked by hand from the first two (`test_asn1_x696` has OER's). PER writes a time as the SEQUENCE of small integers its row of
X.691's Table 2 names, so a peer can write component values that no time has, and those are refused
one by one. TIME itself is refused by name everywhere: which encoding a value of it takes is said by
the property settings of X.680 38, which this compiler does not model.

An instant has as many texts as there are clocks and accuracies to write it by (X.680 46.3, 47.3), and
X.690 11.7 and 11.8 have one of it: so a canonical rule writes the same octets whichever a value is, and
reads what it wrote and no other. A local time that does not say how far it is from UTC has no such text.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from fractions import Fraction

from bcir.asn1 import cgen
from bcir.asn1.admit import same_value, violations
from bcir.asn1.codec import Strictness
from bcir.asn1.encode_plan import compile_encode_plan
from bcir.asn1.generate import random_value
from bcir.asn1.gser import decode_gser, encode_gser
from bcir.asn1.jer import JerRules, decode_jer, encode_jer
from bcir.asn1.layout import encoded_bits_fit, layout
from bcir.asn1.oer import OerRules, decode_oer, encode_oer
from bcir.asn1.per import PerVariant, decode_per, encode_per
from bcir.asn1.schema import Component, Contained, Primitive, Reference, Sequence
from bcir.asn1.tags import Asn1Error, Universal
from bcir.asn1.tlv import decode_one, encode_tlv
from bcir.asn1.tool import decode as decoded
from bcir.asn1.tool import encode as encoded
from bcir.asn1.values import TIME_TYPES, canonical_time, time_violation
from bcir.asn1.xer import XerRules, decode_xer, encode_xer
from bcir.frontends.asn1 import Asn1SemanticError, compile_module
from bcir.tests.asn1_c_codecs import Codecs, refuses
from bcir.toolchain import host_c_compiler

#: The host's C compiler, without which the generated C is asked nothing: `asn1-time-range.json` requires it.
_CC = host_c_compiler()
U, A = PerVariant.UNALIGNED, PerVariant.ALIGNED
UTC, GENERALIZED, DATE, CLOCK, DATE_TIME, DURATION, IRI, RELATIVE_IRI, TIME = (
    Primitive(universal, universal.name.replace("_", "-"))
    for universal in (
        Universal.UTC_TIME,
        Universal.GENERALIZED_TIME,
        Universal.DATE,
        Universal.TIME_OF_DAY,
        Universal.DATE_TIME,
        Universal.DURATION,
        Universal.OID_IRI,
        Universal.RELATIVE_OID_IRI,
        Universal.TIME,
    )
)

#: X.691 32's encodings: the type, the time, UPER and APER. A DATE is a CHOICE of four years (two
#: bits), then the month and the day; 2010-01-31 is 00 0101 0000 11110.
_TIMES = (
    (DATE, "2010-01-31", "143c", "143c"),
    (DATE, "2005-01-01", "0000", "0000"),
    (DATE, "2020-12-31", "3efc", "3efc"),
    (DATE, "2024-02-29", "40c780", "40031e00"),
    (DATE, "2276-12-31", "7fefc0", "40ffbf00"),
    (DATE, "1749-05-06", "8010a0", "80004280"),
    (DATE, "1700-01-01", "c081a90000", "c00206a40000"),
    (DATE, "2277-01-01", "c082394000", "c00208e50000"),
    (DATE, "1582-01-01", "c0818b8000", "c002062e0000"),
    (DATE, "9999-12-31", "c089c3efc0", "c002270fbf00"),
    (CLOCK, "00:00:00", "000000", "000000"),
    (CLOCK, "24:00:00", "c00000", "c00000"),
    (CLOCK, "23:59:60", "bf7e00", "bf7e00"),
    (DATE_TIME, "2020-12-31T24:00:00", "3efd8000", "3efd8000"),
    (DURATION, "P3W", "2006", "2006"),
    (DURATION, "P1Y", "8004", "8004"),
    (DURATION, "PT0S", "0200", "0200"),
    (DURATION, "P1Y0M", "c00400", "c00400"),
    (DURATION, "P1Y2M3DT4H5M6S", "de0441881430", "de0441881430"),
    (DURATION, "PT1.500S", "03028fa0", "03028001f4"),
    (DURATION, "P40Y", "80809400", "80800128"),
    (DURATION, "P0.5W", "21000028", "2100000005"),
    (
        DURATION,
        "P100Y20M40DT40H70M70.12345S",
        "df80b2404520251012880a34051a020b023039",
        "df80016480011480012880012880014680014680010580023039",
    ),
)

#: A DURATION's second spelling, the canonical one, UPER and APER of both (X.690 11.9.1, X.691
#: 32.6.3): a zero element before the last, and a comma before the fraction.
_REWRITTEN = (
    ("P1Y0M3D", "P1Y3D", "900430", "900430"),
    ("PT0,25H", "PT0.25H", "09008190", "0900800019"),
    ("P0Y29M0DT0H0M20S", "P29MT20S", None, None),
)

#: X.690 8.26's contents octets, under the types' own tags: the hyphens, the colons and the "T" are
#: gone, and a DURATION's "P".
_CONTENTS = (
    (DATE, "1985-04-12", "1f1f083139383530343132"),
    (CLOCK, "15:27:35", "1f2006313532373335"),
    (DATE_TIME, "1985-11-14T15:27:35", "1f210e3139383531313134313532373335"),
    (DURATION, "P29MT20S", "1f220732394d54323053"),
    (IRI, "/ISO", "1f23042f49534f"),
    (IRI, "/\xe9/\u65e5\u672c", "1f230a2fc3a92fe697a5e69cac"),
    (IRI, "/a-b/a--b/abc--d/ab-c-d", "1f23172f612d622f612d2d622f6162632d2d642f61622d632d64"),
    (IRI, "/2/40/3", "1f23072f322f34302f33"),
    (IRI, "/ISO/39/40", "1f230a2f49534f2f33392f3430"),
    (IRI, "/Iso/40", "1f23072f49736f2f3430"),
    (RELATIVE_IRI, "a/b", "1f2403612f62"),
    (RELATIVE_IRI, "3/0/40", "1f2406332f302f3430"),
)

#: What names no value of its type.
_NONE = (
    (DATE, "2010-02-29", "2010-02-30", "2010-13-01", "2010-00-01", "2010-01-00", "2010-1-1"),
    (DATE, "20100131", "10-01-31", "12010-01-31", "2010-01-31 ", "2010-01", "", "\u0662010-01-31"),
    # Year=Basic begins with 1582 (X.680 38.4.1, 38.4.3, Table 6).
    (DATE, "1581-12-31", "0128-02-29", "0000-01-01"),
    (DATE_TIME, "1581-12-31T23:59:59", "1581-12-31T24:00:00"),
    (CLOCK, "24:00:01", "24:01:00", "25:00:00", "23:60:00", "23:59:61", "23:59", "235959", "1:2:3"),
    (DATE_TIME, "2020-12-31 24:00:00", "2020-02-30T00:00:00", "2020-12-31T24:00:01", "2020-12-31"),
    (DURATION, "P", "PT", "P1", "1Y", "P1YT", "P01Y", "P1.5Y2M", "P1W2D", "P1Y2W", "P-1Y", "PT1.S"),
    (DURATION, "P1S", "PT1Y", "p1y", "P1M2Y", "P1Y ", "", "P\u0661Y"),
    (IRI, "ISO", "", "/", "//a", "/a/", "/01", "/a b", "/a\tb", "/(a)", '/"a"', "/\ud800", "/a%20b"),
    (RELATIVE_IRI, "/a", "", "a//b", "a/", "00", "a b", "a\n"),
    # A label begins and ends with no hyphen and has not two as its third and fourth characters (X.660 7.5.4).
    (IRI, "/-", "/-a", "/2/a-", "/ab--c", "/xn--a", "/\xe9\u65e5--", "/a---b", "/12--3"),
    (RELATIVE_IRI, "-1", "1/a-", "ab--"),
    # Of the root there are the arcs 0 to 2, and 0 to 39 beneath its first two (X.660 7.6).
    (IRI, "/3", "/10", "/3/a", "/0/40", "/1/100/a", "/ISO/40", "/ITU-T/41/1"),
)  # fmt: skip


def _refused(call, *args, **options) -> str:
    try:
        got = call(*args, **options)
    except Asn1Error as exc:
        return str(exc)
    raise AssertionError((call.__name__, args, options, got))


def _read(kind, octets: bytes, strictness=Strictness.DER):
    return kind.decode(decode_one(octets), strictness=strictness)


def _encoders(kind):
    """Every rail that writes these types."""
    return (
        lambda value: encode_tlv(kind.encode(value)),
        lambda value: encode_per(kind, value),
        lambda value: encode_per(kind, value, variant=A),
        lambda value: encode_xer(kind, value),
        lambda value: encode_xer(kind, value, rules=XerRules.BASIC),
        lambda value: encode_jer(kind, value),
        lambda value: encode_jer(kind, value, rules=JerRules.BASIC),
        lambda value: encode_oer(kind, value),
        lambda value: encode_oer(kind, value, rules=OerRules.BASIC),
    )


def _decoders(kind):
    return (
        lambda octets: _read(kind, octets),
        lambda octets: decode_per(octets, kind),
        lambda octets: decode_per(octets, kind, variant=A),
        lambda octets: decode_xer(octets, kind),
        lambda octets: decode_xer(octets, kind, rules=XerRules.BASIC),
        lambda octets: decode_jer(octets, kind),
        lambda octets: decode_jer(octets, kind, rules=JerRules.BASIC),
        lambda octets: decode_oer(kind, octets, rules=OerRules.CANONICAL),
        lambda octets: decode_oer(kind, octets),
    )


def test_a_time_is_the_sequence_of_small_integers_its_table_row_names():
    for kind, text, uper, aper in _TIMES:
        assert encode_per(kind, text).hex() == uper, text
        assert encode_per(kind, text, variant=A).hex() == aper, text
        assert decode_per(bytes.fromhex(uper), kind) == text
        assert decode_per(bytes.fromhex(aper), kind, variant=A) == text
    for text, canonical, uper, aper in _REWRITTEN:
        for variant, octets in ((U, uper), (A, aper)):
            got = encode_per(DURATION, text, variant=variant)
            assert got == encode_per(DURATION, canonical, variant=variant), text
            assert octets is None or got.hex() == octets, (text, got.hex())
            assert decode_per(got, DURATION, variant=variant) == canonical
        got = encode_oer(DURATION, text)
        assert got == encode_oer(DURATION, canonical), text
        assert decode_oer(DURATION, got) == canonical


def test_contents_octets_are_the_notation_without_its_separators():
    for kind, text, octets in _CONTENTS:
        assert encode_tlv(kind.encode(text)).hex() == octets, text
        for strictness in Strictness:
            assert _read(kind, bytes.fromhex(octets), strictness) == text
        # 8.21.1, 8.22.1, 8.26: each is primitive, in BER too.
        data = bytes.fromhex(octets)
        parts = bytes([data[0] | 0x20, data[1], len(data) - 1, 0x04]) + data[2:]
        assert "shall be primitive" in _refused(_read, kind, parts, Strictness.BER)
    # DER writes a DURATION one way, and BER reads what 11.9.1 rewrites.
    for octets, text in (("1f220554302c3548", "PT0.5H"), ("1f22063159304d3344", "P1Y3D")):
        assert _read(DURATION, bytes.fromhex(octets), Strictness.BER) == text
        assert "11.9" in _refused(_read, DURATION, bytes.fromhex(octets))
    # PER sends the same contents octets of the two identifiers, after their length (26, 27).
    for variant in (U, A):
        for kind, text, octets in _CONTENTS[4:]:
            got = encode_per(kind, text, variant=variant)
            assert (
                got == bytes.fromhex(octets)[2:] and decode_per(got, kind, variant=variant) == text
            )


def test_what_names_no_value_is_refused_by_every_encoder_and_every_decoder():
    for kind, *texts in _NONE:
        separators = {"DATE": "-", "TIME-OF-DAY": ":", "DATE-TIME": "-:T"}.get(kind.name, "")
        for text in texts:
            assert violations(kind, text), (kind.name, text)
            for encode in _encoders(kind):
                _refused(encode, text)
            plain = "".join(c for c in text if c not in separators)
            octets = plain.encode("utf-8", "surrogatepass")
            if kind is DURATION:  # the contents octets have no "P" (8.26.5)
                octets = octets[1:] if octets[:1] == b"P" else b"P" + octets
            tag = int(kind.universal)
            if kind is CLOCK and text == "235959" or kind is DATE and text == "20100131":
                assert _read(
                    kind, bytes([0x1F, tag, len(octets)]) + octets
                )  # spelled as X.690 does
            else:
                for strictness in Strictness:
                    _refused(_read, kind, bytes([0x1F, tag, len(octets)]) + octets, strictness)
            if kind in (IRI, RELATIVE_IRI):
                for variant in (U, A):
                    _refused(decode_per, bytes([len(octets)]) + octets, kind, variant=variant)
            name = kind.name.replace("-", "_")
            for rules in XerRules:
                body = f"<{name}>{text}</{name}>".encode("utf-8", "surrogatepass")
                bare = text.strip()
                if rules is XerRules.BASIC and bare != text and not violations(kind, bare):
                    assert decode_xer(body, kind, rules=rules) == bare  # BASIC-XER's white space
                else:
                    _refused(decode_xer, body, kind, rules=rules)
            for rules in JerRules:
                body = '"{}"'.format(
                    text.replace('"', '\\"').replace("\t", "\\t").replace("\n", "\\n")
                )
                _refused(decode_jer, body.encode("utf-8", "surrogatepass"), kind, rules=rules)


def _uper(bits: str) -> bytes:
    bits = "".join(bits.split())
    bits += "0" * (-len(bits) % 8)
    return bytes(int(bits[k : k + 8], 2) for k in range(0, len(bits), 8))


def test_per_component_values_that_no_time_has_are_refused():
    """X.691 32's SEQUENCE types hold more values than the times do."""
    clock, day = "00101 000011 000100", "0000 11110"
    good = (
        (DATE, "00 0101" + day, "2010-01-31"),
        (CLOCK, clock, "05:03:04"),
        (DURATION, "00001000 0 00101", "PT5H"),
        (DURATION, "00000011 0 000000 0 00 0 0000000101", "PT0.5S"),
    )
    for kind, bits, text in good:
        assert decode_per(_uper(bits), kind) == text
    bad = (
        # 2010 in `remainder`, whose years are those the other three have not; and a year of five.
        (DATE, "11 00000010 0000011111011010" + day, "'immediate' is the one that holds it"),
        (DATE, "11 00000010 0010011100010000" + day, "four digits"),
        (DATE, "11 00000001 11111111" + day, "four digits"),
        (DATE, "11 00000010 0000011000101101" + "1011 11110", "is not a DATE"),  # 31 December 1581
        (DATE, "00 0101 0001 11101", "is not a DATE"),  # 30 February
        (CLOCK, "11000 000000 000001", "is not a TIME-OF-DAY"),  # 24:00:01
        (CLOCK, "11001 000000 000000", "outside the range's 25 values"),  # hours over 24, minutes over 59, seconds over 60
        (CLOCK, "00000 111100 000000", "outside the range's 60 values"),
        (CLOCK, "00000 000000 111101", "outside the range's 61 values"),
        (DATE_TIME, "00 0101" + day + "11000 000001 000000", "is not a DATE-TIME"),
        (DURATION, "00000000", "weeks if, and only if"),
        (DURATION, "00000001 0 00 0 0000000101", "weeks if, and only if"),
        (DURATION, "10100000 0 00001 0 000011", "weeks if, and only if"),
        (DURATION, "11010000 0 00001 0 0000 0 00011", "zero element is absent"),
        (DURATION, "00000011 0 000001 0 00 0 0000001010", "is not one of 1 digits"),
        (DURATION, "00000011 0 000001 1 00000010 01111111 11111111 0 0000001010",
         "digits, the most"),
    )  # fmt: skip
    for kind, bits, why in bad:
        said = _refused(decode_per, _uper(bits), kind)
        assert why in said, (kind.name, bits, said)
    # No fraction has a number of digits below 0, however far below: past a machine's number, and past the digits that
    # Python writes of one.
    for below in (1, (1 << 63) + 1, 10**5000):
        octets = (-below).to_bytes(below.bit_length() // 8 + 1, "big", signed=True)
        size = f"{len(octets):08b}" if len(octets) < 128 else f"{0x8000 | len(octets):016b}"
        count = "".join(f"{octet:08b}" for octet in octets)
        said = _refused(
            decode_per, _uper(f"00000011 0 000001 1 {size} {count} 0 0000000101"), DURATION
        )
        assert "is not one of" in said and len(said) < 200, (below.bit_length(), said[:300])


#: The second of a type's last minute that is its greatest, and its notation around the seconds: DER's, which every
#: rule writes, then what BER alone has beside it (X.690 11.7, 11.8).
_SECONDS = (
    (UTC, 59, ("1612312359{}Z", "2401011200{}Z"), ("1612312359{}+0100",)),
    (
        GENERALIZED,
        60,
        ("201612312359{}Z", "202401011200{}Z", "201612312359{}.5Z"),
        ("201612312359{}", "201612312359{},25-0130", "201612312359{}.50Z"),
    ),
)


def test_a_generalized_time_has_a_leap_second_and_a_utc_time_none():
    """X.680 46.3 a) 2) has the time of day of ISO 8601, whose 60th second is a leap second's, and 47.3 b) 2) ends a
    UTCTime's at 59. That is so on every rail, and in the generated C, of DER's form and of BER's others."""
    rows = [
        (kind, form.format(second), second <= last, form in others)
        for kind, last, forms, others in _SECONDS
        for form in forms + others
        for second in (59, 60, 61)
    ]
    for kind, text, held, _other in rows:
        assert (time_violation(kind.universal, text) is None) is held, text
        assert (violations(kind, text) == []) is held, text
    # What each rule has of a text that it does not look at: COER and ALIGNED PER a length and the characters,
    # UNALIGNED PER seven bits of each.
    wires, values = [], [(kind.name, text) for kind, text, _held, other in rows if not other]
    for kind, text, held, other in rows:
        raw = bytes([len(text)]) + text.encode()
        bits = f"{len(text):08b}" + "".join(f"{ord(c):07b}" for c in text)
        for rule, octets in (
            ("coer", raw),
            ("uper", _uper(bits)),
            ("aper", raw),
            ("der!", bytes([kind.universal]) + raw),
            ("der", bytes([kind.universal]) + raw),
        ):
            wires.append((rule, kind, octets, held and (rule == "der" or not other)))
    for rule, kind, octets, held in wires:
        given = {"der": "ber", "der!": "der"}.get(rule, rule)
        assert refuses(kind, octets, given) is not held, (rule, octets)
    for kind, text, held, other in rows:
        for encode, decode in zip(_encoders(kind), _decoders(kind)):
            if held and not other:
                assert decode(encode(text)) == text
            elif not held:
                _refused(encode, text)
    if _CC is None:
        return
    types = {kind.name: kind for kind, *_ in _SECONDS}
    codecs = Codecs(types, list(types), ["coer", "uper", "aper", "der"], values)
    held = [held for _kind, _text, held, other in rows if not other]
    for rule in ("coer", "uper", "aper", "der"):
        for want, got in zip(held, codecs.ask([("enc", rule, at) for at in range(len(values))])):
            assert (got.split()[0] == "OK") is want and (want or got == "ERR 4"), (rule, got)
    asks = [("dec", rule, kind.name, octets) for rule, kind, octets, _held in wires]
    for (rule, _kind, octets, want), got in zip(wires, codecs.ask(asks)):
        # BER's other forms are read, and are none that DER writes.
        assert (got == "ERR 3") is not want, (rule, octets, got)


def test_random_times_and_identifiers_come_back_on_every_rail():
    rng, drawn = random.Random(20261223), {}
    for kind in (UTC, GENERALIZED, DATE, CLOCK, DATE_TIME, DURATION, IRI, RELATIVE_IRI):
        for _ in range(150):
            value = random_value(kind, rng)
            drawn.setdefault(kind.name, []).append(value)
            assert violations(kind, value) == []
            octets = [encode(value) for encode in _encoders(kind)]
            for wire, decode in zip(octets, _decoders(kind)):
                assert decode(wire) == value, (kind.name, value)
            for rule, wire in (("uper", octets[1]), ("aper", octets[2]), ("coer", octets[-1])):
                assert encoded_bits_fit(layout(kind, rule), wire), (kind.name, rule, value)
    # Among them the ends of what each type has.
    for kind, starts in (
        (UTC, ("50", "49")),
        (DATE, ("1582", "9999")),
        (DATE_TIME, ("1582", "9999")),
    ):
        for start in starts:
            assert any(value.startswith(start) for value in drawn[kind.name]), (kind.name, start)
    assert any(value[12:14] == "60" for value in drawn[GENERALIZED.name])


def test_time_is_refused_by_name_and_so_is_a_rail_that_has_no_rule_for_the_rest():
    said = "built from X.680 38 property settings"
    for encode in _encoders(TIME):
        assert said in _refused(encode, "2010-01")
    for rule in ("uper", "aper", "coer"):
        assert said in _refused(layout, TIME, rule)
    for variant in (U, A):
        assert said in _refused(decode_per, b"\x00\x00", TIME, variant=variant)
    for rules in OerRules:
        assert said in _refused(decode_oer, TIME, b"\x00\x00", rules=rules)
    for strictness in Strictness:
        assert said in _refused(_read, TIME, bytes.fromhex("0e07323031302d3031"), strictness)
    for kind, text in ((DATE, "2010-01-31"), (CLOCK, "00:00:00"), (DATE_TIME, "2010-01-31T00:00:00"),
                       (DURATION, "P1Y"), (IRI, "/a"), (RELATIVE_IRI, "a"), (TIME, "2010")):  # fmt: skip
        assert "RFC 3641 predates" in _refused(encode_gser, kind, text)
        assert "no leaf rule" in _refused(compile_encode_plan, kind, module="M", type_name="T")
        # The generated C has every one but TIME, and a byte rule none.
        rules = [cgen.COER, cgen.UPER, cgen.APER, "der"] if kind is TIME else []
        for rule in [*rules, cgen.ByteRule("b", {})]:
            asked = _refused(cgen.generate, {"T": kind}, ["T"], rules=[rule], prefix="t_")
            assert ("T is a TIME" if kind is TIME else f"has no {kind.name}") in asked, asked


def _main() -> int:
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())


# --- the texts of one time ---------------------------------------------------------------------------

GENERALIZED = Primitive(Universal.GENERALIZED_TIME, "GeneralizedTime")
UTC = Primitive(Universal.UTC_TIME, "UTCTime")
VISIBLE = Primitive(Universal.VISIBLE_STRING, "VisibleString")

#: Each canonical rule, and its basic one.
_RULES = {
    "der": "ber",
    "coer": "boer",
    "uper": "buper",
    "aper": "baper",
    "cxer": "xer",
    "cjer": "jer",
}

#: What the canonical rules write of a time (X.690 11.7, 11.8, 11.9.1), and other texts of it.
_TEXTS = (
    (GENERALIZED, "20261228120000Z", "2026122812Z", "2026122812.0Z", "202612281200,00Z", "2026122821+09",
     "202612290145+1345", "20261228033000-0830"),
    # a fraction of an hour, of a minute, and of a second that ends in a zero
    (GENERALIZED, "20261228123359.9976Z", "2026122812.566666Z", "202612281233.99996Z", "20261228110359,99760-0130"),
    # into another day, month and year; no 29 February in 2100
    (GENERALIZED, "20270101010000Z", "20261231200000-0500", "2026123120-05"),
    (GENERALIZED, "20261231230000Z", "2027010100+01"),
    (GENERALIZED, "20270430233000Z", "202705010030+0100"),
    (GENERALIZED, "20280229233000Z", "202803010030+0100"),
    (GENERALIZED, "21000301003000Z", "210002282330-0100"),
    # a leap second, which is the 60th of its minute by every clock and no second of the next day (X.680 46.3)
    (GENERALIZED, "20161231235960Z", "20170101005960+0100", "20161231185960-05", "20161231235960,0Z"),
    (GENERALIZED, "20161231235960.5Z", "20170101051460,50+0515", "20161231202960.500-0330"),
    (UTC, "261228123400Z", "2612281234Z", "2612281434+0200", "261228040400-0830"),
    (UTC, "000101003000Z", "9912312330-0100"),
    (UTC, "991231233000Z", "0001010030+0100"),
    (UTC, "000229003000Z", "0002282330-0100"),
    (DURATION, "P1Y3D", "P1Y0M3D"),
    (DURATION, "PT0.25H", "PT0,25H", "P0DT0.25H"),
    (DURATION, "P29MT20S", "P0Y29M0DT0H0M20S"),
)  # fmt: skip

#: Times that the canonical rules have no text of, and why.
_NO_TEXT = (
    ("20261228123400", "does not say how far it is from UTC"),
    ("2026122812", "does not say how far it is from UTC"),
    ("202612281234,5", "does not say how far it is from UTC"),
    ("99991231233000-0100", "a year that has not four digits"),
    ("00000101003000+0100", "a year that has not four digits"),
)

#: Two DURATIONs each: a week is not seven days, nor one half as exact as fifty hundredths (X.680 38.2.3).
_TWO = (("P1W", "P7D"), ("PT1.5S", "PT1.50S"), ("P1Y", "P1Y0M"), ("PT60S", "PT1M"))

#: A leap second and the second after it, which are two by every clock.
_LEAPS = (
    ("20161231235960Z", "20170101000000Z"),
    ("20161231235960.5Z", "20170101000000.5Z"),
    ("20170101005960+0100", "20170101000000Z"),
    ("20161231185960-05", "20161231190000-05"),
)


def _type(body: str, name: str = "T"):
    source = f"M DEFINITIONS AUTOMATIC TAGS ::= BEGIN {body} END"
    return compile_module(source, "t.asn1").module.types[name]


def _sent(kind, text: str, rule: str) -> bytes | None:
    """What a sender that knows no canonical text has of `text` in the octets of `rule`, a canonical one: None for a
    DURATION in PER and OER, whose octets are of its elements and have no text."""
    if rule == "der":
        contents = (text[1:] if kind is DURATION else text).encode()
        number = int(kind.universal)
        return bytes([*([0x1F] if number > 30 else ()), number, len(contents)]) + contents
    if kind is not DURATION:
        if rule in ("uper", "aper"):  # BASIC-PER's encoder writes one text, too (X.691 10.6.5)
            kind = VISIBLE
        return encoded(kind, text, _RULES[rule])
    if rule in ("coer", "uper", "aper"):
        return None
    shown = canonical_time(kind.universal, text)
    return encoded(kind, shown, rule).replace(shown.encode(), text.encode())


def test_every_text_of_a_time_is_written_as_the_canonical_rules_have_it():
    for kind, text, *others in _TEXTS:
        only = _type(f'T ::= {kind.name} ("{others[0]}")')  # a constraint names a time, too
        for rule, basic in _RULES.items():
            octets = encoded(kind, text, rule)
            assert octets == _sent(kind, text, rule) or kind is DURATION, (rule, text)
            assert decoded(kind, octets, rule) == text, (rule, text)
            for other in others:
                assert same_value(kind, other, text) and violations(only, other) == [], other
                if kind is not DURATION:  # GSER is no canonical encoding (RFC 3641 3.2)
                    assert encode_gser(kind, other) == f'"{other}"'.encode(), other
                assert encoded(kind, other, rule) == octets, (rule, other)
                if rule in ("uper", "aper"):  # X.691 10.6.5 holds BASIC-PER to that text as well
                    assert encoded(kind, other, basic) == octets, (basic, other)
                sent = _sent(kind, other, rule)
                if sent is not None:  # which the basic rule reads, and the canonical one refuses
                    _refused(decoded, kind, sent, rule)
                    want = text if kind is DURATION else other
                    assert decoded(kind, sent, basic) == want, (rule, other)
    assert violations(only, "P29MT21S")
    for text, why in _NO_TEXT:
        for rule, basic in _RULES.items():
            assert why in _refused(encoded, GENERALIZED, text, rule), (rule, text)
            if rule in ("uper", "aper"):
                assert why in _refused(encoded, GENERALIZED, text, basic), (basic, text)
            sent = _sent(GENERALIZED, text, rule)
            _refused(decoded, GENERALIZED, sent, rule)
            assert decoded(GENERALIZED, sent, basic) == text, (rule, text)
    for leap, after in _LEAPS:
        assert not same_value(GENERALIZED, leap, after), (leap, after)
    for one, other in _TWO:
        assert not same_value(DURATION, one, other), (one, other)
        for rule in _RULES:
            octets = encoded(DURATION, one, rule)
            assert octets != encoded(DURATION, other, rule), (rule, one, other)


def _random_text(kind, rng: random.Random) -> tuple[str, str]:
    """A text of an instant by some clock and to some accuracy, and the canonical one: worked out with `datetime` and
    `Fraction`, and with nothing of the module under test."""
    utc = kind is UTC
    years = range(1951, 2049) if utc else (2, 4, 100, 1900, 2000, 9998, rng.randrange(2, 9999))
    year = rng.choice(years)
    day = datetime(year, 1, 1) + timedelta(days=rng.randrange(365))
    if rng.random() < 0.3:  # the first or the last of a month
        day = max(day.replace(day=1) - timedelta(days=rng.randrange(2)), datetime(year, 1, 1))
    unit = rng.choice((60, 1) if utc else (3600, 60, 1))  # of the last field that is written
    clock = rng.choice((0, 86399, rng.randrange(86400))) // unit * unit
    form = {3600: "%H", 60: "%H%M", 1: "%H%M%S"}[unit]

    def shown(when: datetime, form: str) -> str:
        head = f"{when.year % 100:02d}" if utc else f"{when.year:04d}"
        return head + when.strftime("%m%d" + form)

    text, fraction, zone = shown(day + timedelta(seconds=clock), form), Fraction(0), "Z"
    if not utc and rng.random() < 0.6:
        digits = "".join(rng.choice("000123456789") for _ in range(rng.choice((1, 2, 5, 30))))
        text += rng.choice(".,") + digits
        fraction = Fraction(int(digits), 10 ** len(digits)) * unit
    if rng.random() < 0.7:
        ahead = rng.choice((0, 60, -60, 23 * 60 + 59, rng.randrange(-23 * 60, 23 * 60)))
        zone = f"{'-' if ahead < 0 else '+'}{abs(ahead) // 60:02d}{abs(ahead) % 60:02d}"
        clock -= ahead * 60
        if not utc and ahead % 60 == 0 and rng.random() < 0.5:
            zone = zone[:3]
    whole = fraction.numerator // fraction.denominator
    out, rest = shown(day + timedelta(seconds=clock + whole), "%H%M%S"), fraction - whole
    out += "." if rest else ""
    while rest:
        rest *= 10
        out += str(rest.numerator // rest.denominator)
        rest -= rest.numerator // rest.denominator
    if (
        not utc and unit == 1 and rng.random() < 0.1
    ):  # a leap second, which `datetime` has not, by both clocks
        text, out = f"{text[:12]}60{text[14:]}", f"{out[:12]}60{out[14:]}"
    return text + zone, out + "Z"


def test_each_canonical_rule_reads_what_it_wrote_of_every_kind_of_time():
    """Whatever text the value was, and wherever it stands: what was written is read, as a text that is written alike,
    of the instant that `datetime` finds."""
    rng = random.Random(20261228)
    seen = set()
    for kind in (GENERALIZED, UTC, DATE, CLOCK, DATE_TIME, DURATION):
        seen.add(kind.universal)
        if kind in (GENERALIZED, UTC):
            pairs = [_random_text(kind, rng) for _ in range(200)]
            for text, want in pairs:
                assert canonical_time(kind.universal, text) == want, text
            texts = [text for text, _want in pairs]
        else:
            texts = [random_value(kind, rng) for _ in range(40)]
            texts += [other for of, _text, *others in _TEXTS if of is kind for other in others]
        name = kind.name
        whole = _type(
            f'T ::= SEQUENCE {{ t {name}, d {name} DEFAULT "{texts[0]}", l SET OF {name}, '
            f"c CHOICE {{ x {name}, y NULL }} }}"
        )
        for k, text in enumerate(texts):
            value = {"t": text, "d": texts[k - 1], "l": [texts[k - 1], text], "c": ("x", text)}
            for rule in _RULES:
                for of, given in ((kind, text), (whole, value)):
                    octets = encoded(of, given, rule)
                    back = decoded(of, octets, rule)
                    assert encoded(of, back, rule) == octets, (rule, given)
                    assert same_value(of, back, given), (rule, given, back)
    assert seen == TIME_TYPES - {Universal.TIME}, seen


def test_a_component_at_its_default_is_left_out_whatever_text_of_the_time_it_is():
    """X.690 11.5 and its like in the others, of a DEFAULT that is a time: by the time (X.680 38.2.3, 46.3, 47.3). A
    reader of what has none there gives the DEFAULT's own text. CXER writes it, in its one text (X.693 9.5)."""
    for kind, *texts in _TEXTS:
        for default in texts:
            held = _type(f'T ::= SEQUENCE {{ a INTEGER, t {kind.name} DEFAULT "{default}" }}')
            other = _type(f"T ::= SEQUENCE {{ a INTEGER, t {kind.name} OPTIONAL }}")
            for text in texts:
                given = {"a": 1, "t": text}
                for rule in _RULES:
                    octets = encoded(held, given, rule)
                    if rule == "cxer":
                        assert decoded(held, octets, rule) == {"a": 1, "t": texts[0]}, octets
                        continue
                    assert octets == encoded(other, {"a": 1}, rule), (rule, default, text)
                    assert decoded(held, octets, rule) == {"a": 1, "t": default}, (rule, text)
                    _refused(decoded, held, encoded(other, given, rule), rule)
    # behind a reference too, which a type that is built in Python may have
    named = Sequence((Component("t", Reference("S", {"S": UTC}), default="2612281234Z"),), "T")
    assert encoded(named, {"t": "2612281434+0200"}, "der") == bytes.fromhex("3000")
    local = {"t": "2026122812"}
    kind = _type('T ::= SEQUENCE { t GeneralizedTime DEFAULT "2026122812" }')
    for rule in _RULES:
        if rule == "cxer":  # which has no text of this DEFAULT, and no encoding without it
            assert "how far it is from UTC" in _refused(encoded, kind, {}, rule)
            continue
        assert decoded(kind, encoded(kind, {}, rule), rule) == local, rule
        assert encoded(kind, local, rule) == encoded(kind, {}, rule), rule


def modules(count: int, seed: int) -> list[str]:
    """Modules whose lowering asks what a text of a time names: a value of an open type is its DER, and an addition at
    its DEFAULT is not there, so that a value may lack `b` (X.680 25.15), whatever text it is given in."""
    rng = random.Random(seed)
    pairs = [(of, a, b) for of, *texts in _TEXTS for a in texts for b in (texts[0], texts[-1])]
    pairs += [(GENERALIZED, text, "20261228120000Z") for text, _why in _NO_TEXT]
    pairs += [(DURATION, one, other) for one, other in _TWO]
    pairs += [(GENERALIZED, leap, after) for leap, after in _LEAPS]
    for of in (GENERALIZED, UTC) * (count // 4):
        text, shown = _random_text(of, rng)
        pairs += [(of, text, shown), (of, text, _random_text(of, rng)[0])]
    return [
        "M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n" + body + "\nEND\n"
        for of, one, other in pairs
        for body in (
            f'v TYPE-IDENTIFIER.&Type ::= {of.name} : "{one}"',
            f'T ::= SEQUENCE {{ a INTEGER, ..., b INTEGER, t {of.name} DEFAULT "{one}" }}\n'
            f'v T ::= {{ a 1, t "{other}" }}',
        )
    ]


def test_a_time_that_der_has_no_text_of_is_written_only_where_it_is_read():
    """What an open type holds, or a string with a contents constraint, has its DER in a value of a rule of text, and
    such a time has none: the rule refuses to write it there, as it refuses to read it, though the basic form of the
    rule keeps the text where a time stands alone. BASIC-OER holds octets of its own there, and a string with ENCODED
    BY those of the rule that is named."""
    rules = {*_RULES, *_RULES.values(), "gser"} - {"ber"}  # BCIR writes DER for BER
    kept, own = {"boer", "xer", "jer", "gser"}, {"boer"}
    places = (  # what `H` stands in, a value of it, and the rules that write such a time there
        ("H", lambda held: held, kept),
        ("OCTET STRING (CONTAINING H)", Contained, own),
        ("BIT STRING (CONTAINING H)", Contained, own),
        (
            "SEQUENCE { i CL.&id ({S}), v CL.&V ({S}{@i}) }",
            lambda held: {"i": 1, "v": Contained(held)},
            own,
        ),
        ("OCTET STRING (CONTAINING H ENCODED BY {2 1 5 0})", Contained, rules),  # BASIC-XER
    )
    kinds = (
        ("GeneralizedTime", lambda text: text),
        ("SEQUENCE { g GeneralizedTime }", lambda text: {"g": text}),
        ("SEQUENCE OF GeneralizedTime", lambda text: [text]),
        ("CHOICE { g GeneralizedTime }", lambda text: ("g", text)),
        ("OCTET STRING (CONTAINING GeneralizedTime ENCODED BY {2 1 5 0})", Contained),
    )

    def written(kind, value, rule: str) -> bytes:
        return encode_gser(kind, value) if rule == "gser" else encoded(kind, value, rule)

    def read(kind, octets: bytes, rule: str):
        return decode_gser(octets, kind) if rule == "gser" else decoded(kind, octets, rule)

    for place, around, by in places:
        for body, holding in kinds:
            types = "CL ::= CLASS { &id INTEGER UNIQUE, &V } S CL ::= { {&id 1, &V H} }"
            kind = _type(f"T ::= {place} H ::= {body} {types}")
            for text, why in _NO_TEXT:
                value = around(holding(text))
                for rule in rules:
                    if rule in by or "ENCODED" in body:
                        octets = written(kind, value, rule)
                        back = read(kind, octets, rule)
                        assert written(kind, back, rule) == octets, (place, body, text, rule)
                    else:
                        assert why in _refused(written, kind, value, rule), (
                            place,
                            body,
                            text,
                            rule,
                        )


def test_a_module_names_a_time_by_any_of_its_texts():
    taken = refused = 0
    for text in modules(120, seed=3):
        try:
            compile_module(text, "t.asn1")
        except Asn1SemanticError as exc:
            assert "25.15" in str(exc) or "(X.690 11.7.1)" in str(exc), (text, exc)
            refused += 1
        else:
            taken += 1
    assert taken > 150 and refused > 40, (taken, refused)


def test_the_generated_ber_decoder_has_a_time_as_der_writes_it():
    """BER in, DER out: `cgen_der`'s decoder reads every text of a time and has the one that its encoder writes, so
    that what it is of a sender with another clock is what the oracle makes of it. A time without one stays, for the
    encoder to refuse; the DER-in decoder refuses every other text; and a DEFAULT is left out by its time."""
    from bcir.asn1.cgen_der import DER
    from bcir.tests.test_asn1_cgen import _ARENA, _schema_codec

    source = (
        "M DEFINITIONS AUTOMATIC TAGS ::= BEGIN T ::= SEQUENCE { g GeneralizedTime OPTIONAL, u UTCTime OPTIONAL, "
        'd GeneralizedTime DEFAULT "2026122812", e UTCTime DEFAULT "2612281434+0200" } END'
    )
    kind = compile_module(source, "t.asn1").module.types["T"]
    rng = random.Random(20261229)
    texts = [(0x80, text) for of, *all_ in _TEXTS if of is GENERALIZED for text in all_]
    texts += [(0x81, text) for of, *all_ in _TEXTS if of is UTC for text in all_]
    texts += [(0x80, text) for text, _why in _NO_TEXT]
    texts += [(0x82, text) for text in ("2026122812", "20261228120000", "20261228120000Z")]
    texts += [(0x83, text) for text in ("261228123400Z", "2612281234Z", "2612281235Z")]
    texts += [(0x80, _random_text(GENERALIZED, rng)[0]) for _ in range(600)]
    texts += [(0x81, _random_text(UTC, rng)[0]) for _ in range(200)]
    values = [{{0x80: "g", 0x81: "u", 0x82: "d", 0x83: "e"}[tag]: text} for tag, text in texts[:60]]
    run = _schema_codec(source, "T", [DER], values, probe="v.g.n")
    if run is None:
        return  # no C compiler on this host
    for index, value in enumerate(values):
        try:
            want = "OK " + encoded(kind, value, "der").hex()
        except Asn1Error:
            want = "ERR 4"
        assert run([f"enc der {index}"]) == [want], (value, want)
    lines, wants = [], []
    for tag, text in texts:
        data = bytes([0x30, len(text) + 2, tag, len(text)]) + text.encode()
        for rule in ("der", "der!"):
            try:
                value = decoded(kind, data, "ber" if rule == "der" else "der")
            except Asn1Error:
                want = None
            else:
                try:
                    want = encoded(kind, value, "der").hex()
                except Asn1Error:
                    want = ""
            lines.append(f"dec {rule} {_ARENA} {data.hex()}")
            wants.append((rule, text, want, len(text) if tag == 0x80 else 0))
    short = []
    for line, (rule, text, want, kept), got in zip(lines, wants, run(lines)):
        if want is None:
            assert got.startswith("ERR"), (rule, text, got)
            continue
        if not want:  # a time that DER has no text of
            assert got == f"REENCODE 4 {kept}", (rule, text, got)
            continue
        said, used, octets, *_rest = got.split()
        assert (said, octets) == ("OK", want), (rule, text, got)
        if int(used):  # its text, which is the sender's where that is DER's
            assert want != line.split()[-1], (rule, text, got)
            short.append(line.replace(f" {_ARENA} ", f" {int(used) - 1} "))
    assert len(short) > 500 and set(run(short)) == {"ERR 5"}  # an arena of an octet less
