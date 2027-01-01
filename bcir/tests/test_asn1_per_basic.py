"""BASIC-PER in, CANONICAL-PER out: what the oracle and the generated C read of the spellings that one value has.

3GPP's specifications name BASIC-PER, so a peer may write what X.691 leaves to a sender of it, and the generated C
has a reader for that beside its canonical one (`cgen.generate(..., basic=True)`: `<rule>_decode_basic_<T>`).
`bcir.asn1.per` lists the differences of the two rule sets with their clauses, in three groups, and `_CLAUSES`
here has an encoding of each, written out by hand: what is left to a sender, what is fixed and read all the
same, and what is fixed and refused. `bcir.tests.asn1_per_sender` writes random values with those choices taken
at random, inside of open types too.
"""

from __future__ import annotations

import functools
import os
import random
from collections import Counter

from bcir.asn1 import cgen, tool
from bcir.asn1.generate import random_value
from bcir.asn1.schema import as_contained
from bcir.asn1.tags import Asn1Error, Universal
from bcir.asn1.values import BitString
from bcir.frontends.asn1 import compile_module
from bcir.tests.asn1_c_codecs import Codecs, has_later, in_c, sanitized
from bcir.tests.asn1_per_sender import BEYOND, LEFT, Sender
from bcir.toolchain import host_c_compiler

_CC = host_c_compiler()
_VARIANTS = (("uper", "buper"), ("aper", "baper"))  # each canonical rule and the basic one
_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"

_SMALL = """Small DEFINITIONS AUTOMATIC TAGS ::= BEGIN
Listed ::= SEQUENCE { a SEQUENCE OF BOOLEAN DEFAULT {TRUE}, b BOOLEAN }
Grown ::= SEQUENCE { a BOOLEAN, ..., b SEQUENCE OF BOOLEAN DEFAULT {TRUE} }
Bracketed ::= SEQUENCE { a BOOLEAN, ..., [[ b CHOICE { c INTEGER (0..3) } DEFAULT c : 1 ]] }
Numbers ::= SET (SIZE (2)) OF INTEGER (0..3)
Both ::= SEQUENCE { a SET OF INTEGER (0..3) DEFAULT {1, 2}, b BOOLEAN }
Free ::= BIT STRING { p(0), q(1) }
Held ::= BIT STRING { p(0) } (SIZE (1..4))
Wide ::= BIT STRING { p(0) } (SIZE (4 | 24))
Grows ::= BIT STRING { p(0) } (SIZE (2, ...))
Plain ::= SEQUENCE { a INTEGER (0..3) DEFAULT 2, b BOOLEAN }
Later ::= SEQUENCE { a BOOLEAN, ..., b BOOLEAN OPTIONAL }
Hollow ::= SEQUENCE { a BOOLEAN, ..., [[ b BOOLEAN OPTIONAL ]] }
Usual ::= SEQUENCE { a BOOLEAN, ..., [[ b INTEGER (0..3) DEFAULT 2 ]] }
Rooted ::= INTEGER (0..7, ...)
Four ::= BIT STRING (SIZE (4, ...))
Octet ::= OCTET STRING (SIZE (1, ...))
Single ::= SEQUENCE (SIZE (1, ...)) OF BOOLEAN
Letter ::= IA5String (SIZE (1, ...))
Whole ::= INTEGER (-9223372036854775808..9223372036854775807)
Any ::= INTEGER
From ::= INTEGER (3..MAX)
Pick ::= CHOICE { a BOOLEAN, ..., b BOOLEAN }
Real ::= REAL (0 | WITH COMPONENTS { mantissa (-16777215..16777215), base (2), exponent (-149..104) })
Truth ::= BOOLEAN
Octets ::= OCTET STRING
Far ::= INTEGER (0..1099511627775)
END"""

#: X.691's clause, the type, a value's one canonical encoding, and another that says the same value. `|` is where
#: the ALIGNED variant pads to an octet. What a sender of BASIC-PER may write:
_LEFT = (
    ("19.5", "Listed", "0 1", "1 | 00000001 1 1"),
    ("19.5", "Both", "0 1", "1 | 00000010 01 10 1"),
    ("22.2", "Both", "0 1", "1 | 00000010 10 01 1"),
    ("19.5", "Grown", "0 1", "1 1 0 000000 1 | 00000010 00000001 10000000"),
    ("19.5", "Bracketed", "0 1", "1 1 0 000000 1 | 00000001 10100000"),
    ("22.2", "Numbers", "01 10", "10 01"),
)
#: What it may not, and a reader of BASIC-PER reads:
_BEYOND = (
    ("16.2", "Free", "00000001 1", "00000010 10"),
    ("16.2", "Free", "00000000", "00000011 000"),
    ("16.3", "Held", "00 | 1", "11 | 1000"),
    ("16.3", "Held", "00 | 0", "01 | 00"),
    ("16.3", "Wide", "00000 | 0100", "10100 | 0100 00000000 00000000 0000"),
    ("16.3", "Wide", "00000 | 0100", "00110 | 0100 000000"),
    ("16.3", "Wide", "10100 | 00000001 00000000 00000000", "00100 | 00000001"),
    ("16.3", "Grows", "0 10", "1 | 00000011 100"),
    ("19.5", "Plain", "0 1", "1 10 1"),
    ("19.1", "Later", "0 1", "1 1 0 000000 0"),
    ("19.1", "Later", "0 0", "1 0 0 000010 000"),
    ("19.9", "Hollow", "0 1", "1 1 0 000000 1 | 00000001 00000000"),
    ("19.5", "Usual", "0 1", "1 1 0 000000 1 | 00000001 11000000"),
)
_16K = "00000000" * 16384
#: What no sender may write and every reader refuses:
_FIXED = (
    ("13.1", "Rooted", "0 011", "1 | 00000001 00000011"),
    ("16.6", "Four", "0 1010", "1 | 00000100 1010"),
    ("17.3", "Octet", "0 11111111", "1 | 00000001 11111111"),
    ("20.4", "Single", "0 1", "1 | 00000001 1"),
    ("30.4", "Letter", "0 {A}", "1 | 00000001 {A}"),
    ("11.8.2", "Any", "00000001 00000001", "00000010 00000000 00000001"),
    ("11.7.4", "From", "00000001 00000001", "00000010 00000000 00000001"),
    ("11.9.3.6", "Any", "00000001 00000001", "10000000 00000001 00000001"),
    ("11.6.1", "Pick", "1 0 000000 | 00000001 10000000", "1 1 | 00000001 00000000 | 00000001 10000000"),
    ("11.9.3.4", "Later", "1 1 0 000000 1 | 00000001 10000000", "1 1 1 | 00000001 1 | 00000001 10000000"),
    ("15.2", "Real", "00000011 10000000 00000000 00000001", "00000011 10000000 11111111 00000010"),
    ("11.1.3", "Truth", "1", "1 0000001"),
    ("11.1.3", "Truth", "1", "1 0000000 00000000"),
    ("11.9.3.8", "Octets", f"11000010 {_16K} {_16K} 00000000", f"11000001 {_16K} 11000001 {_16K} 00000000"),
)  # fmt: skip
#: And one that the ALIGNED variant alone has, which says of a range past 64K in how many octets a number is.
_COUNTED = (("11.5.7.4", "Far", "000 | 00000101", "001 | 00000000 00000101"),)


def _spelled(bits: str, aligned: bool) -> bytes:
    out = ""
    for part in (
        bits.replace("{A}", "01000001" if aligned else "1000001").replace(" ", "").split("|")
    ):
        out += "0" * (-len(out) % 8 if aligned else 0) + part
    out += "0" * (-len(out) % 8)
    return int(out, 2).to_bytes(len(out) // 8, "big")


@functools.cache
def _types(text: str) -> dict:
    return compile_module(text, "basic.asn1").module.types


def _read(kind, octets: bytes, reading: str, writing: str) -> str:
    """What reading `octets` under `reading` comes to, in the words of `Codecs.ask`: the value written again
    under `writing`, an open type's from the value it was read as; and of a BIT STRING, how many bits it is. The C
    has a status for what a later version added and no value, so an open type with that in it stays as it came."""
    try:
        value = tool.decode(kind, octets, reading)
    except Asn1Error:
        return "ERR"
    if has_later(value):
        return "ERR 5"
    bits = f" {value.bit_length}" if isinstance(value, BitString) else ""
    try:
        value = in_c(kind, as_contained(kind, value, tool.carrier(writing)), value, writing)
        return f"OK {tool.encode(kind, value, writing).hex()}{bits}"
    except Asn1Error:
        return "UNWRITABLE 4"


def _alike(requests, wanted, answers) -> None:
    assert len(requests) == len(wanted) == len(answers) > 0
    for request, want, got in zip(requests, wanted, answers):
        if got != want and not (want == "ERR" and got.startswith("ERR ")):
            raise AssertionError(tuple(str(part)[:600] for part in (*request, got, want)))


def test_each_clause_that_the_rule_sets_differ_in_and_each_they_share_has_its_reading():
    """The three groups of `bcir.asn1.per`, an encoding of each clause by hand, on the oracle and in C: the
    canonical readers refuse every second spelling as malformed, and those of BASIC-PER read the first two
    groups as the value that the canonical spelling is, with no 0 bit more or fewer at its end."""
    types = _types(_SMALL)
    roots = sorted({row[1] for rows in (_LEFT, _BEYOND, _FIXED, _COUNTED) for row in rows})
    strings = {root: "v->value.n" for root in roots if _is_bits(types[root])}
    requests, wanted = [], []
    for aligned, (canonical, basic) in enumerate(_VARIANTS):
        counted = _COUNTED if aligned else ()
        for rows, reads in ((_LEFT, True), (_BEYOND, True), (_FIXED + counted, False)):
            for clause, root, first, second in rows:
                one, other = _spelled(first, bool(aligned)), _spelled(second, bool(aligned))
                value = _read(types[root], one, canonical, canonical)
                assert one != other and value.split()[:2] == ["OK", one.hex()], (clause, root)
                for octets, reading, want in (
                    (one, canonical, value),
                    (one, basic, value),
                    (other, canonical, "ERR 3"),
                    (other, basic, value if reads else "ERR 3"),
                ):
                    said = _read(types[root], octets, reading, canonical)
                    said = said == want.replace("ERR 3", "ERR") or said[:200]
                    assert said is True, (clause, root, reading, octets.hex()[:200], said)
                    requests.append(("dec", reading, root, octets))
                    wanted.append(want)
    if _CC is None:
        return
    codecs = Codecs(types, roots, [cgen.UPER, cgen.APER], probes=strings, basic=True)
    _alike(requests, wanted, codecs.ask(requests))


def _is_bits(kind) -> bool:
    return getattr(kind, "universal", None) == Universal.BIT_STRING


_TIMES = """Times DEFINITIONS AUTOMATIC TAGS ::= BEGIN
U ::= UTCTime
G ::= GeneralizedTime
V ::= VisibleString
END"""
#: A text, whether it is a time of the type at all, and how DER spells that (X.690 11.7, 11.8): a time that does
#: not say how far it is from UTC in no way.
_TEXTS = (
    ("U", "240229120000Z", True, "240229120000Z"),
    ("U", "2402291200Z", True, "240229120000Z"),
    ("U", "240229120000+0000", True, "240229120000Z"),
    ("U", "2402291200-0130", True, "240229133000Z"),
    ("U", "2402291200", False, None),
    ("U", "230229120000Z", False, None),
    ("U", "240229120000+2400", False, None),
    ("G", "20240229120000Z", True, "20240229120000Z"),
    ("G", "20240229120000.5Z", True, "20240229120000.5Z"),
    ("G", "20240229120000.50Z", True, "20240229120000.5Z"),
    ("G", "20240229120000,5Z", True, "20240229120000.5Z"),
    ("G", "2024022912Z", True, "20240229120000Z"),
    ("G", "202402291200.25", True, None),
    ("G", "20240229120000+01", True, "20240229110000Z"),
    ("G", "20240229120000.Z", False, None),
    ("G", "2024022924Z", False, None),
    ("G", "2024-02-29", False, None),
)


def test_basic_per_reads_every_time_x680_admits_and_no_encoder_writes_but_ders():
    """X.691 10.6.5 encodes a time as the VisibleString it is defined to be and holds it to X.690 11.7 and 11.8
    under both rule sets, whose encoders write that text of it. A reader of BASIC-PER reads the others that X.680
    admits: the oracle has the text as it came, and C has DER's."""
    types = _types(_TIMES)
    requests, wanted = [], []
    for canonical, basic in _VARIANTS:
        for root, text, is_time, ders in _TEXTS:
            octets = tool.encode(types["V"], text, canonical)
            one = "UNWRITABLE 4"
            if ders:
                one = "OK " + tool.encode(types["V"], ders, canonical).hex()
            for reading, reads in ((canonical, text == ders), (basic, is_time)):
                try:
                    value = tool.decode(types[root], octets, reading)
                    assert reads and value == text, (reading, root, text, value)
                except Asn1Error as exc:
                    assert not reads, (reading, root, text, str(exc))
                requests.append(("dec", reading, root, octets))
                wanted.append(one if reads else "ERR 3")
            for rule in (canonical, basic):
                try:
                    said = "OK " + tool.encode(types[root], text, rule).hex()
                except Asn1Error:
                    said = "UNWRITABLE 4"
                assert said == one, (rule, root, text, said)
    if _CC is None:
        return
    codecs = Codecs(types, ["U", "G"], [cgen.UPER, cgen.APER], basic=True)
    _alike(requests, wanted, codecs.ask(requests))


_RELAY = """Relay DEFINITIONS AUTOMATIC TAGS ::= BEGIN
FIELD ::= CLASS { &id INTEGER (0..255) UNIQUE, &Value } WITH SYNTAX { ID &id TYPE &Value }
Fields FIELD ::= { { ID 1 TYPE Item } | { ID 2 TYPE Flags } | { ID 3 TYPE Kinds } | { ID 4 TYPE Relay }, ... }
Field ::= SEQUENCE { id FIELD.&id ({Fields}), value FIELD.&Value ({Fields}{@id}) }
Relay ::= SEQUENCE {
  id INTEGER (0..70000), flags Flags, held BIT STRING { p(0), q(2) } (SIZE (3..20)),
  some BIT STRING { r(1) } (SIZE (4, ...)) OPTIONAL, kinds Kinds DEFAULT {},
  items SEQUENCE (SIZE (0..5)) OF Item DEFAULT {{ v 2 }}, at UTCTime OPTIONAL, when GeneralizedTime OPTIONAL,
  on BOOLEAN DEFAULT TRUE, pick Pick DEFAULT u : 3, name IA5String (SIZE (0..4)) DEFAULT "ab", ...,
  late INTEGER (0..9) DEFAULT 7, [[ x BOOLEAN OPTIONAL, y Item DEFAULT { v 1 } ]],
  [[ must INTEGER (0..99), may Kinds OPTIONAL ]], fields SEQUENCE (SIZE (0..3)) OF Field OPTIONAL }
Flags ::= BIT STRING { a(0), b(1), z(9) }
Kinds ::= SET (SIZE (0..4)) OF Item
Item ::= SEQUENCE { v INTEGER (0..300), w BIT STRING { s(0) } DEFAULT { s }, ..., t OCTET STRING OPTIONAL }
Pick ::= CHOICE { u INTEGER (0..7), n NULL, ..., l Item, m SET (SIZE (0..9)) OF BOOLEAN, f Field }
END"""
_ROOTS = ("Relay", "Field", "Kinds", "Item", "Pick")


def test_an_addition_at_its_default_is_not_sent_where_a_mandatory_one_before_it_is_absent():
    """X.691 19.5 leaves a DEFAULT of a composite type to a sender of BASIC-PER, and the oracle sends one that it is
    given. But no version of the type has `b` and not `a` (X.680 25.13, 25.15), and the one that has `a` alone
    refuses such an encoding, so `b` stays out with it, also where a decoder has put it at its DEFAULT. The octets are
    written out by hand."""
    given = {"c": True, "b": {"d": False}}
    for added in ("a BOOLEAN, b SEQUENCE { d BOOLEAN } DEFAULT { d FALSE }", "a BOOLEAN"):
        lines = f"T ::= SEQUENCE {{ c BOOLEAN, ..., {added} }} V ::= SEQUENCE {{ c BOOLEAN, ..., [[ {added} ]] }}"
        module = compile_module(f"M DEFINITIONS AUTOMATIC TAGS ::= BEGIN {lines} END", "m").module
        if "DEFAULT" in added:
            kinds = module.types
            for name in "TV":
                for _canonical, basic in _VARIANTS:
                    read = tool.decode(kinds[name], b"\x40", basic)
                    assert read == given, (name, basic, read)
                    for value in (given, read):
                        assert tool.encode(kinds[name], value, basic) == b"\x40", (name, basic)
            whole = {**given, "a": True}
            assert tool.encode(kinds["T"], whole, "buper").hex() == "c0e030002000"
            assert tool.encode(kinds["T"], whole, "baper").hex() == "c0e001800100"
            assert tool.encode(kinds["V"], whole, "buper").hex() == "c0407000"
            assert tool.encode(kinds["V"], whole, "baper").hex() == "c04001c0"
        else:  # the version before
            older = module.types["T"]
            for _canonical, basic in _VARIANTS:
                assert tool.decode(older, b"\x40", basic) == {"c": True}
            for octets, basic in (("c0a02000", "buper"), ("c0a00100", "baper")):
                try:
                    tool.decode(older, bytes.fromhex(octets), basic)
                except Asn1Error as refusal:
                    assert "25.15" in str(refusal), refusal
                else:
                    raise AssertionError(f"{octets} has `b` without `a`, and {basic} read it")


def test_a_sender_that_takes_no_choice_writes_canonical_per():
    """What `Sender` puts together by itself is what the oracle writes, which holds the one to the other."""
    types = _types(_RELAY)
    for rule, _basic in _VARIANTS:
        for root in _ROOTS:
            for seed in range(60 if _THOROUGH else 20):
                value = random_value(types[root], seed, octets=None)
                octets, taken = Sender(rule, random.Random(seed)).message(types[root], value)
                want = tool.encode(types[root], value, rule)
                assert octets == want and not taken, (rule, root, seed, octets.hex(), want.hex())


def _messages(rule: str, count: int, may, often: float):
    """(root, value, canonical octets, spelled octets, the choices in them) of `count` seeds of each root."""
    types = _types(_RELAY)
    for root in _ROOTS:
        for seed in range(count):
            value = random_value(types[root], seed, octets=None)
            rng = random.Random(f"{rule} {root} {seed}")
            octets, taken = Sender(rule, rng, may, often).message(types[root], value)
            yield root, value, tool.encode(types[root], value, rule), octets, taken


def _damaged(octets: bytes, rng: random.Random) -> bytes:
    how = rng.randrange(4)
    if how == 0:
        return octets[: rng.randrange(len(octets))]
    if how == 1:
        return octets + bytes([rng.randrange(256)])
    out = bytearray(octets)
    for _ in range(how - 1):
        out[rng.randrange(len(out))] ^= 1 << rng.randrange(8)
    return bytes(out)


def _spellings(count: int, damaged: int, sanitize: bool = False) -> None:
    """Every spelling the sender chose, and `damaged` copies of each, read by both readers of both rails; and
    each value written canonically by the C that has both."""
    types = _types(_RELAY)
    requests, wanted, values, seen = [], [], [], Counter()
    for canonical, basic in _VARIANTS:
        for may in (LEFT, LEFT | BEYOND):
            for root, value, one, octets, taken in _messages(canonical, count, may, 0.4):
                kind, seen = types[root], seen + taken
                if may is LEFT and len(values) < 200:
                    requests.append(("enc", canonical, len(values)))
                    wanted.append("OK " + one.hex())
                    values.append((root, value))
                outside = [name for name in taken if not name.endswith(" open")]
                for reading in (canonical, basic):
                    said = _read(kind, octets, reading, canonical)
                    if reading == basic:  # one value, whatever was chosen
                        assert said == "OK " + one.hex(), (taken, said)
                    elif outside:  # a second spelling, and refused as one
                        assert said == "ERR", (taken, said)
                        said = "ERR 3"
                    else:  # in an open type alone: its octets stay what they are, and no value
                        assert said == "OK " + octets.hex(), (taken, said)
                    requests.append(("dec", reading, root, octets))
                    wanted.append(said)
                rng = random.Random(octets)
                for _ in range(damaged):
                    data = _damaged(octets, rng)
                    for reading in (canonical, basic):
                        requests.append(("dec", reading, root, data))
                        wanted.append(_read(kind, data, reading, canonical))
    assert {name.removesuffix(" open") for name in seen} == LEFT | BEYOND, seen
    assert {
        name.removesuffix(" open") for name in seen if name.endswith(" open")
    } == LEFT | BEYOND, seen
    if _CC is None:
        return
    how = sanitized() if sanitize else {}
    codecs = Codecs(types, _ROOTS, [cgen.UPER, cgen.APER], values, basic=True, **how)
    _alike(requests, wanted, codecs.ask(requests))


def test_every_spelling_a_sender_chooses_is_the_one_value_to_basic_per_and_refused_by_canonical_per():
    """The oracle and the generated C, both variants, over values with every choice there is taken at random, and
    over copies of them with octets changed, cut off or added: read alike or refused alike."""
    _spellings(40, 2)


def test_the_readers_of_basic_per_survive_a_sanitized_campaign():
    if _CC is None or not _THOROUGH:
        return
    _spellings(150, 6, sanitize=True)


def test_a_file_without_the_reader_of_basic_per_has_no_trace_of_it():
    """`basic` is asked for: the canonical codec alone is the C it is without the reader, and a rule outside X.691
    has no such reader to give."""
    types = _types(_RELAY)
    for rule in (cgen.UPER, cgen.APER):
        alone = cgen.generate(types, ["Relay"], rules=[rule], prefix="t_")
        both = cgen.generate(types, ["Relay"], rules=[rule], prefix="t_", basic=True)
        assert "basic" not in alone.source + alone.header
        assert set(both.entry_points) - set(alone.entry_points) == {f"t_{rule}_decode_basic_Relay"}
    mixed = cgen.generate(types, ["Relay"], rules=[cgen.COER, cgen.UPER], prefix="t_", basic=True)
    assert not any("coer_decode_basic" in name for name in mixed.entry_points)
    try:
        cgen.generate(types, ["Relay"], rules=[cgen.COER, "der"], prefix="t_", basic=True)
    except Asn1Error as exc:
        assert "BASIC-PER" in str(exc)
    else:
        raise AssertionError("a reader of BASIC-PER was generated for no rule of X.691")
