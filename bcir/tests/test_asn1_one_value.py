"""Which values are one value: named bits with 0 bits behind them, and a component at its DEFAULT.

The 0 bits at the end of a BIT STRING with a NamedBitList say nothing (X.680 22.7), and a rule that has one encoding for
a value says how many of them it has: X.690 11.2.2 none, X.691 16.2 none where PER sees no SIZE and 16.3 as few as the
effective size constraint allows. (X.696 31.6 has a constraint of its own: `test_asn1_oer_sizes`.) With a marker in the
SIZE that number is another in another version of the type, and a reader has the bits that came. A component at its
DEFAULT is left out by the same rules (X.690 11.5, X.691 19.5, X.696 31.9), whichever way the value is written down: a
SET OF in another order, a REAL of another mantissa and exponent, 0 bits at the end of named bits, a DEFAULT further in
that is there or is not. The oracle and the generated C are held to octets that are worked out here.
"""

from __future__ import annotations

import itertools
import os
import random
from decimal import Decimal

from bcir.asn1 import tool
from bcir.asn1.admit import violations
from bcir.asn1.codec import NULL, Oid
from bcir.frontends.asn1 import compile_module
from bcir.tests.asn1_c_codecs import Codecs, by_hand, refuses, sanitized
from bcir.tests.asn1_per_reference import Fields, bit_string
from bcir.tests.test_asn1_x682_codecs import bits_of
from bcir.toolchain import host_c_compiler

_CC = host_c_compiler()
_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"


def _types(text: str) -> dict:
    return compile_module(f"T DEFINITIONS AUTOMATIC TAGS ::= BEGIN {text} END", "t").module.types


def _how() -> dict:
    return (sanitized() if _THOROUGH and _CC else {}) | {"level": "-O0"}


# --- named bits ---------------------------------------------------------------------------------

#: SIZE constraints: how each is written; the sizes of its root and of its additions, up to 60; and the least and the
#: greatest of the root as PER sees them. The additions are None where there is no marker.
_SIZES = (
    ("", range(61), None, (0, None)),
    ("(SIZE (4..8))", range(4, 9), None, (4, 8)),
    ("(SIZE (3))", (3,), None, (3, 3)),
    ("(SIZE (20))", (20,), None, (20, 20)),
    ("(SIZE (2 | 5))", (2, 5), None, (2, 5)),
    ("(SIZE (2..4, ..., 9))", (2, 3, 4), (9,), (2, 4)),
    ("(SIZE (8, ...))", (8,), (), (8, 8)),
    ("(SIZE (3..MAX))", range(3, 61), None, (3, None)),
    ("(SIZE (0..3 | 6..9 | 40))", (0, 1, 2, 3, 6, 7, 8, 9, 40), None, (0, 40)),
    ("(SIZE (0..2, ..., 5..7 | 30))", (0, 1, 2), (5, 6, 7, 30), (0, 2)),
)
#: A value, and what it is by DER, UNALIGNED and ALIGNED PER, in octets worked by hand.
_BY_HAND = (
    ("", "10000000", ("03020780", "0180", "0180")),
    ("", "0000", ("030100", "00", "00")),
    ("", "", ("030100", "00", "00")),
    ("(SIZE (4..8))", "1", ("03020780", "10", "0080")),
    ("(SIZE (4..8))", "10000001", ("03020081", "9020", "8081")),
    ("(SIZE (2 | 5))", "001", ("03020520", "c8", "c020")),
    ("(SIZE (2 | 5))", "1", ("03020780", "20", "0080")),
    ("(SIZE (2..4, ..., 9))", "0000001", ("03020102", "848100", "80090200")),
    ("(SIZE (3))", "1", ("03020780", "80", "80")),
    ("(SIZE (3))", "", ("030100", "00", "00")),
    ("(SIZE (8, ...))", "0000000001", ("0303060040", "850020", "800a0040")),
)
_RULES = ("der", "uper", "aper")


def _der(bits: str) -> bytes:
    body = bits_of(bits).octets
    return bytes([3, 1 + len(body), -len(bits) % 8]) + body


def _per(bits: str, ends, grows: bool, rule: str) -> bytes:
    fields = Fields(rule == "aper")
    bit_string(fields, bits, ends, grows)
    return fields.octets()


def _least(bits: str, root, more) -> str | None:
    """`bits` with as few 0 bits at the end as the type allows, in its root if one is enough: as they are, where only a
    later version may have so many, and None where no version has."""
    short = bits.rstrip("0")
    known = next((size for size in (*root, *(more or ())) if size >= len(short)), None)
    least = len(short) if known is None and more is not None else known
    return None if least is None else short.ljust(least, "0")


def _of_names() -> tuple[dict, dict]:
    names = {text: f"B{at}" for at, (text, *_) in enumerate(_SIZES)}
    named = "BIT STRING { a(0), b(1), c(2), far(39) }"
    return _types("\n".join(f"{name} ::= {named} {text}" for text, name in names.items())), names


def _some_bits(rng: random.Random, sizes) -> list[str]:
    """Texts of bits of about as many as `sizes`, with 0 bits at their end and without."""
    about = [*sizes][:9] + [*sizes][-2:]
    near = sorted({max(0, n + d) for n in about for d in (-1, 0, 1)})
    out = ["", "0", "1", "00000000", "10000000", "0000000001"]
    for n in rng.sample(near, min(8, len(near))):
        out.append("".join(rng.choices("01", k=n)))
        out.append("".join(rng.choices("01", k=max(1, n // 2))).ljust(n, "0"))
    return out


def test_named_bits_have_the_fewest_0_bits_behind_them():
    """X.690 11.2.2, X.691 16.2 and 16.3. A reader has the value at the least size that its type has for it."""
    types, names = _of_names()
    rng, given, by_size = random.Random(16), [], {row[0]: row[1:] for row in _SIZES}
    for text, bits, octets in _BY_HAND:
        root, more, ends = by_size[text]
        sent = _least(bits, root, more)
        each = (_per(sent, ends, more is not None, rule) for rule in _RULES[1:])
        worked = [_der(bits.rstrip("0")), *each]
        assert [each.hex() for each in worked] == [*octets], (text, bits, worked)
        given.append((text, bits))
    given += [
        (row[0], bits) for row in _SIZES for bits in _some_bits(rng, (*row[1], *(row[2] or ())))
    ]
    rows, none = [], 0
    for text, bits in given:
        root, more, ends = by_size[text]
        kind, value, shortest = types[names[text]], bits_of(bits), _der(bits.rstrip("0"))
        least = _least(bits, root, more)
        if least is None:
            # DER has a form for it, and the oracle leaves it to `admit`. The C has no such value.
            none += 1
            assert violations(kind, value) and tool.encode(kind, value, "der") == shortest
            rows.append((names[text], value, dict.fromkeys(_RULES[1:])))
            continue
        each = {rule: _per(least, ends, more is not None, rule) for rule in _RULES[1:]}
        each["der"] = shortest
        rows.append((names[text], value, each))
        for rule, octets in each.items():
            assert tool.decode(kind, octets, rule) == bits_of(least), (text, bits, rule)
    assert none > 4 and len(rows) > 120, (none, len(rows))
    by_hand(types, rows, **_how())


#: A rule that leaves the number of 0 bits to the sender, the canonical one beside it, and what the generated C calls
#: the reader of each: `der` is its reader of BER, and `der!` that of DER alone.
_BESIDE = (("ber", "der", "der", "der!"), ("buper", "uper", "buper", "uper"), ("baper", "aper", "baper", "aper"))  # fmt: skip


def _sent_by_a_version(needed: int, root, more, others, most: int) -> set:
    """The numbers of bits in which some version of a type sends a value of `needed` bits by a canonical rule. The root
    is in each. Of two versions the later has the additions of the other (X.680 7.1), so that a version has some of
    `more`, which are ours, or all of them and up to `most` of the `others`. The smallest size is taken of all that the
    version has (X.691 16.3), or of the root where one is enough there, as BCIR does. Without a marker (`more` is None)
    there is one version."""
    versions = [()]
    if more is not None:
        versions = [some for n in range(len(more) + 1) for some in itertools.combinations(more, n)]
        for n in range(1, most + 1):
            versions += [(*more, *new) for new in itertools.combinations(others, n)]
    sent = set()
    for additions in versions:
        fit = [size for size in (*root, *additions) if size >= needed]
        if fit:
            sent |= {min(fit), min([size for size in fit if size in root] or fit)}
    return sent


def _hold_readers(types: dict, rows: list, beside) -> None:
    """The readers of `beside` on `rows`: a type's name, the ends of its SIZE's root, whether there is a marker, bits as
    they are sent, whether some version sends them so by a canonical rule, and the value at the type's own fewest. What a
    version sends in PER is read as the bits that came. Anything else is that value for the rule that leaves the 0 bits
    to the sender, and none for the canonical one. Written again, each is at the type's own fewest."""
    asks, wants = [], []
    for name, ends, grows, sent, of_a_version, own in rows:
        for basic, rule, reads, alone in beside:
            if rule == "der":
                octets, again, kept = _der(sent), _der(own.rstrip("0")), sent == sent.rstrip("0")
            else:
                octets, again = (_per(each, ends, grows, rule) for each in (sent, own))
                kept = of_a_version
            value = bits_of(sent if kept and rule != "der" else own)
            where = (name, sent, octets.hex(), rule)
            assert tool.decode(types[name], octets, basic) == value, where
            assert tool.encode(types[name], value, rule) == again, where
            asks += [("dec", reads, name, octets), ("dec", alone, name, octets)]
            wants += [f"OK {again.hex()} {value.bit_length}"] * 2
            if kept:
                assert tool.decode(types[name], octets, rule) == value, where
            else:
                assert refuses(types[name], octets, rule), where
                wants[-1] = "ERR 3"
    refused = wants.count("ERR 3")
    assert len({*wants}) > 40 and len(wants) // 9 < refused < len(wants) // 2, (len(wants), refused)
    _ask(types, [rule for _, rule, *_ in beside], asks, wants, basic=True)


def _ask(types: dict, rules: list, asks: list, wants: list, **how) -> None:
    """What the generated C answers, with the number of bits that its caller has."""
    if _CC is None:
        return
    probes = dict.fromkeys(types, "v->value.n")
    codecs = Codecs(types, list(types), rules, probes=probes, **how, **_how())
    for ask, want, got in zip(asks, wants, codecs.ask(asks)):
        assert got == want, (*ask[:3], ask[3].hex(), got, "and not", want)


def test_only_a_reader_of_all_senders_takes_more_0_bits():
    """The readers of BER and BASIC-PER have the one value of them (X.680 22.7, X.690 11.2.2 NOTE 1). The canonical
    rules take none but the fewest, those of any version of the type."""
    types, names = _of_names()
    rows = []
    for text, root, more, ends in _SIZES:
        sizes, grows = (*root, *(more or ())), more is not None
        between = range(
            ends[0], min(ends[1] or 0, 12) + 1
        )  # a size that is none of the type's among them
        some = sorted({*sizes[:9], *sizes[-2:], *between, *((11, 24) if grows else ())})
        for bits in ("", "1", "01", "0011", "00000001"):
            own = _least(bits, root, more)
            sends = _sent_by_a_version(len(bits), root, more, (11, 24), 2)
            for size in some if own is not None else ():
                if size >= len(bits):
                    sent = bits.ljust(size, "0")
                    rows.append((names[text], ends, grows, sent, size in sends, own))
    assert len(rows) > 200, len(rows)
    _hold_readers(types, rows, _BESIDE)


#: A SIZE, a value and the number of bits that it is sent in, the UPER and the APER of that by hand, and what a reader
#: writes then: nothing, where no version of the type sends it so.
_ACROSS = (
    ("(SIZE (4, ..., 1 | 2))", "1", 1, "80c0", "800180", ("40", "40")),
    ("(SIZE (4, ..., 1 | 2))", "1", 2, "8140", "800280", ("40", "40")),
    ("(SIZE (4, ..., 1 | 2))", "1", 3, "81c0", "800380", None),  # its sender has 1, too
    ("(SIZE (4, ..., 1 | 2))", "1", 4, "40", "40", ("40", "40")),
    ("(SIZE (4, ..., 1 | 2))", "1", 5, "82c0", "800580", None),
    ("(SIZE (4, ..., 1 | 2))", "00001", 5, "8284", "800508", ("8284", "800508")),
    ("(SIZE (2, ...))", "1", 1, "80c0", "800180", ("40", "40")),
    ("(SIZE (2, ...))", "1", 3, "81c0", "800380", None),
    ("(SIZE (2..4, ..., 9))", "00001", 5, "8284", "800508", ("848400", "80090800")),
    ("(SIZE (2..4, ..., 9))", "00001", 9, "848400", "80090800", ("848400", "80090800")),
    ("(SIZE (2..4, ..., 9))", "00001", 10, "850400", "800a0800", None),
    ("(SIZE (2..4, ..., 9))", "001", 9, "849000", "80092000", None),  # every version has 3
)  # fmt: skip


def test_a_version_reads_the_named_bits_that_another_sends():
    """X.680 6 b) and 7.1 to 7.3 with X.691 16.3: the fewest bits that the SIZE allows are others with other additions,
    and a reader does not know which the sender's version has. It takes what one of them sends, and nothing that none
    does; and writes the value in the fewest that its own version has."""
    named = "BIT STRING { a(0), b(1), c(2), last(7) }"
    names = {text: f"H{at}" for at, text in enumerate(dict.fromkeys(row[0] for row in _ACROSS))}
    types = _types("\n".join(f"{name} ::= {named} {text}" for text, name in names.items()))
    asks, wants = [], []
    for text, bits, size, *each, again in _ACROSS:
        kind = types[names[text]]
        for rule, octets, own in zip(_RULES[1:], map(bytes.fromhex, each), again or (None, None)):
            asks.append(("dec", rule, names[text], octets))
            wants.append("ERR 3" if own is None else f"OK {own} {size}")
            if own is None:
                assert refuses(kind, octets, rule), (text, bits, size, rule)
                continue
            value = tool.decode(kind, octets, rule)
            assert value == bits_of(bits.ljust(size, "0")), (text, bits, size, rule, value)
            assert tool.encode(kind, value, rule).hex() == own, (text, bits, size, rule)
    _ask(types, _RULES[1:], asks, wants)


def test_every_version_reads_what_every_other_sends():
    """The same for types with sizes up to seven, each with every version that it can have."""
    rng, sizes = random.Random(22), range(8)
    kinds = {((), ()), ((), (3,)), ((1, 3), (2,)), ((0,), (5, 6))}
    while len(kinds) < (120 if _THOROUGH else 40):
        where = rng.choices("rm.", (2, 2, 3), k=len(sizes))
        kinds.add(tuple(tuple(size for size in sizes if where[size] == part) for part in "rm"))
    lines, rows = [], []
    for at, (root, more) in enumerate(sorted(kinds)):
        name, text = f"T{at}", " | ".join(map(str, root)) or "3 ^ 4"  # the last is of no size
        text += ", ..." + ", " * bool(more) + " | ".join(map(str, more))
        lines.append(f"{name} ::= BIT STRING {{ a(0), last(7) }} (SIZE ({text}))")
        others = [size for size in sizes if size not in (*root, *more)]
        ends = (min(root), max(root)) if root else None
        for needed in sizes:
            bits = "1".rjust(needed, "0") if needed else ""
            own, sends = _least(bits, root, more), _sent_by_a_version(needed, root, more, others, 8)
            for size in sizes[needed:]:
                rows.append((name, ends, True, bits.ljust(size, "0"), size in sends, own))
    _hold_readers(_types("\n".join(lines)), rows, _BESIDE[1:])


def test_the_named_bits_of_another_version_have_their_place_in_a_set():
    """X.691 22.1: a SET OF is in the order of the encodings that were sent. `(SIZE (2, ..., 1))` has {a, b} as 011 and
    {a} as 1 and an octet of 1 and 1, which are 40 and 60 the other way round where {a} is 010."""
    named = "BIT STRING { a(0), b(1) }"
    types = _types(f"S ::= SEQUENCE {{ s SET OF {named} (SIZE (2, ...)), z BOOLEAN }}")
    asks, wants = [], []
    for rule, came, turned, own in (
        ("uper", "02701c", "0280dc", "024e"),
        ("aper", "027001c0", "028001b8", "024e"),
    ):
        octets, other = bytes.fromhex(came), bytes.fromhex(turned)
        value = tool.decode(types["S"], octets, rule)
        assert value == {"s": [bits_of("11"), bits_of("1")], "z": True}, (rule, value)
        assert tool.encode(types["S"], value, rule).hex() == own, rule
        assert refuses(types["S"], other, rule), rule
        asks += [("dec", rule, "S", octets), ("dec", rule, "S", other)]
        wants += [f"OK {own}", "ERR 3"]
    if _CC is None:
        return
    codecs = Codecs(types, ["S"], _RULES[1:], **_how())
    assert codecs.ask(asks) == wants, (codecs.ask(asks), wants)


def test_a_bit_string_without_names_keeps_every_bit():
    """Each bit is of the value there, a 0 at the end too (X.680 22.7 is of a NamedBitList)."""
    types = _types("Any ::= BIT STRING Some ::= BIT STRING (SIZE (4..8))")
    rows = []
    for root, bits, *each in (
        ("Any", "10000000", "03020080", "0880", "0880", "020080"),
        ("Any", "00", "03020600", "0200", "0200", "020600"),
        ("Some", "10000000", "03020080", "9000", "8080", "020080"),
        ("Some", "1000", "03020480", "10", "0080", "020480"),
    ):
        octets = zip((*_RULES, "coer"), map(bytes.fromhex, each))
        rows.append((root, bits_of(bits), dict(octets)))
    by_hand(types, rows)


# --- a component at its DEFAULT ------------------------------------------------------------------

_NAN, _INFINITY = float("nan"), float("inf")
_AB = "SEQUENCE { a INTEGER (0..9) DEFAULT 4, b BOOLEAN }"
_ONE_OF = "CHOICE { a INTEGER (0..9), b BOOLEAN, c INTEGER (0..9), s SET OF INTEGER }"
_DOUBLE = """REAL (0 | -0 | PLUS-INFINITY | MINUS-INFINITY | NOT-A-NUMBER | WITH COMPONENTS
  { mantissa (-9007199254740991..9007199254740991), base (2), exponent (-1074..971) })"""
#: A type and its DEFAULT, values that are the DEFAULT, and values that are not.
_DEFAULTS = (
    # The items of a set have no order, and each is there as often as it is (X.680 28.3); those of a list have one.
    ("SET OF INTEGER (0..99) DEFAULT {3, 1, 1, 2}", ([1, 1, 2, 3], [2, 1, 3, 1]), ([1, 2, 3], [1, 2, 2, 3], [])),
    ("SET OF SET OF INTEGER DEFAULT {{2, 1}, {}, {300}}", ([[], [300], [1, 2]], [[2, 1], [], [300]]), ([[], [1, 2]], [[1], [2], [300]])),
    ("SEQUENCE OF INTEGER DEFAULT {2, 1}", ([2, 1],), ([1, 2], [2], [2, 1, 1], [])),
    (f"SET OF {_AB} DEFAULT {{{{b TRUE}}, {{a 5, b FALSE}}}}",
     ([{"a": 5, "b": False}, {"b": True}], [{"a": 4, "b": True}, {"a": 5, "b": False}]),
     ([{"a": 5, "b": True}, {"b": False}], [{"b": True}])),
    # A DEFAULT further in is the same there and not there.
    (f"{_AB} DEFAULT {{b TRUE}}", ({"b": True}, {"a": 4, "b": True}), ({"b": False}, {"a": 3, "b": True})),
    ("SEQUENCE { a INTEGER DEFAULT 4, b BOOLEAN OPTIONAL, ..., c INTEGER DEFAULT 1 } DEFAULT {}",
     ({}, {"a": 4}, {"c": 1}, {"a": 4, "c": 1}), ({"b": True}, {"a": 5}, {"c": 2})),
    ("SET { a SET OF INTEGER DEFAULT {7, 8}, b BOOLEAN } DEFAULT {b FALSE}",
     ({"b": False}, {"a": [8, 7], "b": False}), ({"a": [7], "b": False}, {"b": True})),
    # An alternative is a part of the value.
    (f"{_ONE_OF} DEFAULT a : 3", (("a", 3),), (("c", 3), ("a", 4), ("b", True), ("s", [3]))),
    (f"{_ONE_OF} DEFAULT s : {{2, 1}}", (("s", [1, 2]), ("s", [2, 1])), (("s", [2]), ("a", 2))),
    # 0 bits at the end count where no bit has a name.
    ("BIT STRING { a(0), b(1), c(2) } DEFAULT {b}", (bits_of("01"), bits_of("010"), bits_of("0100000000")), (bits_of("011"), bits_of("001"), bits_of(""))),
    ("BIT STRING { a(0), b(1), c(2) } (SIZE (4..8)) DEFAULT {b}", (bits_of("0100"), bits_of("01000"), bits_of("01")), (bits_of("0110"), bits_of("0000"))),
    ("BIT STRING { a(0) } DEFAULT {}", (bits_of(""), bits_of("0"), bits_of("000000000")), (bits_of("1"), bits_of("00001"))),
    ("BIT STRING DEFAULT '01'B", (bits_of("01"),), (bits_of("010"), bits_of("0"), bits_of(""))),
    # A REAL of base 2 is none of base 10 (X.680 21.5), and zero has a sign; NOT-A-NUMBER is one value.
    ("REAL DEFAULT 2.5", (Decimal("2.5"), Decimal("2.50"), Decimal("25E-1")), (2.5, Decimal("2.51"), Decimal("-2.5"))),
    ("REAL DEFAULT {mantissa 20, base 2, exponent -3}", (2.5,), (Decimal("2.5"), 2.25, -2.5, _NAN)),
    ("REAL DEFAULT 0", (0.0,), (-0.0, 1.0, Decimal("1"))),
    ("REAL DEFAULT -0", (-0.0,), (0.0, -1.0)),
    ("REAL DEFAULT NOT-A-NUMBER", (_NAN, -_NAN), (_INFINITY, 0.0)),
    ("REAL DEFAULT MINUS-INFINITY", (-_INFINITY,), (_INFINITY, _NAN, -1.0)),
    # One that a C `double` holds, which is compared there and not by its octets.
    (f"{_DOUBLE} DEFAULT 0", (0.0,), (-0.0, 1.0)),
    (f"{_DOUBLE} DEFAULT -0", (-0.0,), (0.0, -1.0)),
    (f"{_DOUBLE} DEFAULT NOT-A-NUMBER", (_NAN, -_NAN), (_INFINITY, 0.0)),
    (f"{_DOUBLE} DEFAULT {{mantissa 5, base 2, exponent -1}}", (2.5,), (2.25, -2.5, _NAN)),
    # A number, a truth, an item, a string.
    ("INTEGER DEFAULT -1", (-1,), (255, 0, 1, -256)),
    ("INTEGER (0..MAX) DEFAULT 128", (128,), (127, 129, 0)),
    ("INTEGER { few(2) } DEFAULT few", (2,), (-2, 3)),
    ("ENUMERATED { x, y(9), z, ..., w } DEFAULT y", (9,), (0, 1, 2)),
    ("BOOLEAN DEFAULT TRUE", (True,), (False,)),
    ("NULL DEFAULT NULL", (NULL,), ()),
    ("OCTET STRING DEFAULT '4B00'H", (b"K\0",), (b"K", b"\0K", b"K\0\0", b"")),
    ("OCTET STRING (SIZE (2)) DEFAULT '4B00'H", (b"K\0",), (b"\0K",)),
    ('IA5String DEFAULT "KL"', ("KL",), ("kl", "K", "KLM", "")),
    ('IA5String (FROM ("KLM")) DEFAULT ""', ("",), ("K",)),
    ('UTF8String DEFAULT "\u00e9"', ("\u00e9",), ("e\u0301", "\u00c9", "")),
    ('BMPString DEFAULT "KL"', ("KL",), ("K", "LK")),
    ("OBJECT IDENTIFIER DEFAULT {1 2 300}", (Oid((1, 2, 300)),), (Oid((1, 2, 301)), Oid((1, 2)))),
    ('UTCTime DEFAULT "261228000000Z"', ("261228000000Z",), ("261228000001Z",)),
    ('TIME-OF-DAY DEFAULT "24:00:00"', ("24:00:00",), ("00:00:00",)),
    ('DURATION DEFAULT "P1Y0M2,50D"', ("P1Y2.50D", "P1Y0M2,50D"), ("P1Y2.5D", "P2.50D", "P1Y2D", "P1Y2M0.50D")),
)  # fmt: skip
_CANONICAL = ("der", "uper", "aper", "coer")
#: Where a component stands: a type that has it among others, the values that these have, and what is written without it.
_PLACES = (
    ("SEQUENCE {{ v {}, z BOOLEAN }}", {"z": True}, ("30038101ff", "40", "40", "00ff")),
    ("SET {{ z BOOLEAN, ..., v {} }}", {"z": True}, ("31038001ff", "40", "40", "00ff")),
    # a version bracket without a component of its own there is no addition; one with another there says that this is not
    ("SEQUENCE {{ z BOOLEAN, ..., [[ v {}, w BOOLEAN OPTIONAL ]], x INTEGER OPTIONAL }}", {"z": True, "x": 5},
     ("30068001ff830105", "c0a04020a0", "c0a0020105", "80ff020640020105")),
    ("SEQUENCE {{ z BOOLEAN, ..., [[ v {}, w BOOLEAN OPTIONAL ]] }}", {"z": True, "w": False},
     ("30068001ff820100", "c0405000", "c0400140", "80ff020780024000")),
)  # fmt: skip


def _with_twins(rows) -> tuple[dict, list]:
    """For each of `rows`, (place, (type and DEFAULT, ...)): a type D<n>, and E<n> with OPTIONAL instead of the DEFAULT."""
    lines, names = [], []
    for at, ((place, *_), (text, *_)) in enumerate(rows):
        of, default, _ = text.rpartition(" DEFAULT ")
        while of.count("{") != of.count("}"):  # that DEFAULT is one further in
            of, default, _ = of.rpartition(" DEFAULT ")
        assert default, text
        lines += [f"D{at} ::= {place.format(text)}", f"E{at} ::= {place.format(of + ' OPTIONAL')}"]
        names.append((f"D{at}", f"E{at}"))
    return _types("\n".join(lines)), names


def _held(rows) -> None:
    """A value at its DEFAULT is not there: its octets are those of the twin without it, and those of the twin with it
    are read by the rules that leave it to the sender, and by no other. Any other value has the octets of the twin."""
    types, names = _with_twins(rows)
    values, asks, wants = [], [], []
    for ((_, beside, without), (text, same, other)), (name, twin) in zip(rows, names):
        absent = dict(zip(_CANONICAL, map(bytes.fromhex, without)))
        assert absent == {rule: tool.encode(types[twin], beside, rule) for rule in absent}, text
        for at, value in enumerate((*same, *other)):
            whole, default = beside | {"v": value}, at < len(same)
            values.append((name, whole))
            for basic, rule, reads, alone in (*_BESIDE, ("boer", "coer", None, "coer")):
                where = (text, str(value)[:80], rule)
                there = tool.encode(types[twin], whole, rule)
                want = absent[rule] if default else there
                said = tool.encode(types[name], whole, rule)
                assert said == want != (there if default else absent[rule]), (*where, said.hex())
                back = tool.decode(types[name], want, rule)
                assert tool.encode(types[name], back, rule) == want, where
                asks += [("enc", rule, len(values) - 1), ("dec", alone, name, want)]
                wants += [f"OK {want.hex()}"] * 2
                if not default:
                    continue
                assert refuses(types[name], there, rule), (*where, there.hex())
                back = tool.decode(types[name], there, basic)
                assert tool.encode(types[name], back, rule) == want, (*where, basic)
                asks.append(("dec", alone, name, there))
                wants.append("ERR 3")
                if reads is not None:  # the C has no reader of BASIC-OER
                    asks.append(("dec", reads, name, there))
                    wants.append(f"OK {want.hex()}")
    if _CC is None:
        return
    codecs = Codecs(types, [name for name, _ in names], _CANONICAL, values, basic=True, **_how())
    for ask, want, got in zip(asks, wants, codecs.ask(asks)):
        root, what = (ask[2], ask[3].hex()) if ask[0] == "dec" else values[ask[2]]
        row = rows[int(root[1:])]
        assert got == want, (*ask[:2], row[0][0], row[1][0], str(what)[:200], got, "and not", want)


def test_a_value_is_its_default_whichever_way_it_is_written_down():
    """X.690 11.5, X.691 19.5, X.696 31.9."""
    _held([(_PLACES[0], row) for row in _DEFAULTS])


def test_a_duration_is_its_default_in_each_of_its_notations():
    """X.680 38.3.6 has a comma for the stop, and zero elements in front of the last one, of the value that has neither in
    X.690 11.9.1. Each rule that leaves out a DEFAULT is asked, those of text among them, for a component of the root and
    for an addition, which BASIC-JER leaves out too; and each canonical one for a DEFAULT that is there all the same."""
    text = "S ::= SEQUENCE {{ v DURATION {0}, z BOOLEAN }} A ::= SEQUENCE {{ z BOOLEAN, ..., v DURATION {0} }}"
    own, twin = (_types(text.format(how)) for how in ('DEFAULT "PT0H0,50S"', "OPTIONAL"))
    octets = {"S": ("30038101ff", "40", "40", "00ff"), "A": ("30038001ff", "40", "40", "00ff")}
    rows = [(r, *row) for r in "SA" for row in zip(_CANONICAL, map(bytes.fromhex, octets[r]))]
    rows += [(root, "xer", b"<SEQUENCE><z><true/></z></SEQUENCE>") for root in "SA"]
    rows += [
        (root, rule, b'{"z":true}') for root, rule in (("S", "cjer"), ("A", "cjer"), ("A", "jer"))
    ]
    for root, rule, absent in rows:
        kind, other = own[root], twin[root]
        for text in ("PT0.50S", "PT0,50S", "PT0H0.50S", "P0Y0M0DT0H0M0,50S"):
            assert tool.encode(kind, {"v": text, "z": True}, rule) == absent, (root, rule, text)
        back = tool.decode(kind, absent, rule)
        assert tool.encode(kind, back, rule) == absent, (root, rule, back)
        there = tool.encode(other, {"v": "PT0.50S", "z": True}, rule)
        assert refuses(kind, there, rule) == (rule not in ("jer", "xer")), (root, rule, there)
        for text in ("PT0.5S", "PT0.500S", "PT0.50M", "PT0S", "PT1M0.50S"):
            where, value = (root, rule, text), {"v": text, "z": True}
            said = tool.encode(kind, value, rule)
            assert absent != said == tool.encode(other, value, rule), (*where, said)
            assert tool.decode(kind, said, rule) == value, (*where, said)


def test_an_addition_at_its_default_is_not_there_either():
    """X.690 11.5, X.691 19.5, 19.7 and 19.9, X.696 31.9: alone, and in a version bracket."""
    every = 1 if _THOROUGH else 3
    _held([(place, row) for at, place in enumerate(_PLACES[1:]) for row in _DEFAULTS[at::every]])
